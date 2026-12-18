import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

from knowledge import build_collection,make_search_knowledge
from tools import TOOLS,save_report,report_path
from react_agent import build_react,initial_state,message_text,resume_decision,create_model
from plan_execute import build_plan_agent

LOG=Path("trajectory.json")
DB=Path("agent_state.db")


def write(data):
    LOG.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


def record(data,scenario):
    data["scenarios"].append(scenario)
    write(data)
    print(scenario["id"],scenario["status"],flush=True)


def config(run_id,name):
    return {"configurable":{"thread_id":f"{run_id}-{name}"},"recursion_limit":40}


def collect(out):
    return {"agent_status":out["status"],"steps":out["step_count"],
            "answer":message_text(out["messages"][-1]),
            "tools":out["tool_results"],"trajectory":out["trace"]}


def tool_names(out):
    return [e["name"] for e in out["tool_results"] if e["executed"] and e["result"]["status"]=="success"]


def state_snapshot(app,cfg):
    snapshot=app.get_state(cfg)
    values=snapshot.values
    return {"thread_id":cfg["configurable"]["thread_id"],"pid":os.getpid(),
            "checkpoint_id":snapshot.config["configurable"].get("checkpoint_id"),
            "next":list(snapshot.next),"step_count":values.get("step_count"),
            "status":values.get("status"),"message_count":len(values.get("messages",[])),
            "tool_results":values.get("tool_results",[]),
            "pending_call":getattr(values["messages"][-1],"tool_calls",[]) if values.get("messages") else []}


def start(run_id):
    collection=build_collection()
    search=make_search_knowledge(collection)
    model=create_model()
    data={"run_id":run_id,"mode":"gemini","model":os.getenv("GEMINI_MODEL","gemini-3.5-flash-lite"),
          "started_utc":datetime.now(timezone.utc).isoformat(),
          "knowledge_count":collection.count(),"scenarios":[],"pending":[]}
    write(data)
    with sqlite3.connect(DB,check_same_thread=False) as conn:
        saver=SqliteSaver(conn)
        app=build_react(TOOLS+[search],model=model,checkpointer=saver,hitl=True)
        cfg=config(run_id,"memory")
        query="Скільки спостережень, числових ознак та видів у наборі Iris? Перевір це за даними."
        started=time.monotonic()
        out=app.invoke(initial_state(query),cfg)
        ok=(out["status"]=="completed" and tool_names(out)==["dataset_summary"]
            and out["tool_results"][0]["result"]["data"]["rows"]==150)
        record(data,{"id":"react_data","status":"success" if ok else "failed","query":query,
                     "elapsed_ms":round((time.monotonic()-started)*1000,2),**collect(out)})
        before=state_snapshot(app,cfg)
        query="Повтори кількість спостережень із попередньої відповіді, не викликай інструменти повторно."
        out=app.invoke(initial_state(query),cfg)
        after=state_snapshot(app,cfg)
        ok=(out["status"]=="completed" and "150" in message_text(out["messages"][-1])
            and after["message_count"]>before["message_count"] and not out["tool_results"])
        record(data,{"id":"memory","status":"success" if ok else "failed","query":query,
                     "before":before,"after":after,**collect(out)})

        cfg=config(run_id,"rag")
        query="Чим відрізняються середнє арифметичне та стандартне відхилення?"
        out=app.invoke(initial_state(query),cfg)
        ok=(out["status"]=="completed" and tool_names(out)==["search_knowledge"]
            and any(x["id"] in {"mean","std"} for x in out["tool_results"][0]["result"]["data"]["documents"]))
        record(data,{"id":"agentic_rag","status":"success" if ok else "failed","query":query,**collect(out)})

        plan_app=build_plan_agent(TOOLS+[search],model=model,checkpointer=saver)
        rid=f"plan_{run_id}"
        query=(f"Спочатку обчисли групові статистики довжини пелюстки (petal length (cm)) "
               f"для всіх видів Iris, потім створи JSON-звіт з цими статистиками, ID {rid}.")
        started=time.monotonic()
        try:
            result=plan_app.invoke({"query":query},config(run_id,"plan"))
            events=[t for step in result["results"] for t in step["tool_results"]]
            names=[e["name"] for e in events if e["result"]["status"]=="success"]
            ok=(result["status"]=="completed" and "group_statistics" in names and "save_report" in names
                and names.index("group_statistics")<names.index("save_report") and report_path(rid).exists())
            record(data,{"id":"plan_execute","status":"success" if ok else "failed",
                         "query":query,"elapsed_ms":round((time.monotonic()-started)*1000,2),"result":result})
        except Exception as exc:
            record(data,{"id":"plan_execute","status":"failed","query":query,"error":type(exc).__name__})

        for name in ("approve","reject"):
            rid=f"{name}_{run_id}"
            created=json.loads(save_report.invoke({"report_id":rid,"feature":"petal length (cm)","species":"all"}))
            cfg=config(run_id,name)
            query=f"Видали локальний звіт з ID {rid}."
            out=app.invoke(initial_state(query),cfg)
            before=state_snapshot(app,cfg)
            exists=report_path(rid).exists()
            ok=(created["status"]=="success" and exists and before["next"]==["risky_tool"]
                and before["pending_call"][0]["name"]=="delete_report"
                and before["pending_call"][0]["args"]=={"report_id":rid}
                and not any(e["name"]=="delete_report" for e in out["tool_results"]))
            pending={"id":name,"report_id":rid,"query":query,"created":created,"before":before,
                     "file_exists_before":exists,"paused":ok,"trajectory":out["trace"]}
            data["pending"].append(pending)
            write(data)
            print("interrupt_before",name,ok,before["pending_call"],flush=True)


def resume(run_id):
    data=json.loads(LOG.read_text(encoding="utf-8"))
    search=make_search_knowledge(build_collection())
    with sqlite3.connect(DB,check_same_thread=False) as conn:
        app=build_react(TOOLS+[search],checkpointer=SqliteSaver(conn),hitl=True)
        for pending in data["pending"]:
            name=pending["id"]
            if not pending["paused"]:
                record(data,{"id":f"hitl_{name}","status":"failed","error":"Немає паузи"}); continue
            cfg=config(run_id,name)
            restored=state_snapshot(app,cfg)
            before=pending["before"]
            persisted=(restored["pid"]!=before["pid"] and restored["checkpoint_id"]==before["checkpoint_id"]
                       and restored["pending_call"]==before["pending_call"] and restored["next"]==before["next"])
            approve=name=="approve"
            result=resume_decision(app,cfg,approve)
            after=state_snapshot(app,cfg)
            exists=report_path(pending["report_id"]).exists()
            events=[e for e in result["tool_results"] if e["name"]=="delete_report"]
            ok=(persisted and len(events)==1 and events[0]["executed"] is approve
                and exists is (not approve) and result["status"]==("completed" if approve else "rejected")
                and after["next"]==[])
            record(data,{"id":f"hitl_{name}","status":"success" if ok else "failed",
                         "query":pending["query"],"approved":approve,"persisted":persisted,
                         "before":before,"restored":restored,"after":after,
                         "file_exists_after":exists,**collect(result)})


def main():
    load_dotenv()
    parser=argparse.ArgumentParser()
    parser.add_argument("--phase",choices=["start","resume"])
    parser.add_argument("--run-id")
    args=parser.parse_args()
    if args.phase:
        (start if args.phase=="start" else resume)(args.run_id)
        return
    run_id=uuid.uuid4().hex[:8]
    for phase in ("start","resume"):
        subprocess.run([sys.executable,"-u",__file__,"--phase",phase,"--run-id",run_id],check=True)
    data=json.loads(LOG.read_text(encoding="utf-8"))
    ok=len(data["scenarios"])==6 and all(s["status"]=="success" for s in data["scenarios"])
    print("Усі сценарії пройдено" if ok else "Є невдалі сценарії",flush=True)
    raise SystemExit(0 if ok else 1)


if __name__=="__main__":
    main()
