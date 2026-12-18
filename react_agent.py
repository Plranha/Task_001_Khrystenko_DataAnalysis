import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from tools import error

MAX_STEPS = 10
TIMEOUT = 120


def create_model():
    load_dotenv()
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                                  timeout=TIMEOUT, max_retries=0)


def message_text(message):
    if isinstance(message.content, str):
        return message.content
    return "\n".join(x if isinstance(x,str) else x.get("text","")
                     for x in message.content if isinstance(x,str) or x.get("type")=="text")


def call_model(model, messages, deadline):
    def pause(seconds):
        left = deadline-time.time()
        if left <= 0 or seconds >= left:
            raise TimeoutError("Вичерпано 120 секунд")
        time.sleep(seconds)

    for attempt in range(4):
        pause(float(os.getenv("LLM_CALL_DELAY","4")))
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(model.invoke, messages)
        try:
            return future.result(timeout=max(0.001, deadline-time.time()))
        except FutureTimeout:
            future.cancel()
            raise TimeoutError("Вичерпано час роботи LLM")
        except Exception as exc:
            temporary = type(exc).__name__ in {"GoogleRateLimitError","GoogleAPIError"} and (
                type(exc).__name__=="GoogleRateLimitError" or "503" in str(exc) or "429" in str(exc))
            if not temporary or attempt == 3:
                raise
            print(f"Gemini: {type(exc).__name__}; повторна спроба {attempt+1}/3", flush=True)
            pause(8*(attempt+1))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


class ReactState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    status: str
    step_count: int
    deadline: float
    seen_calls: list[str]
    tool_results: list[dict]
    trace: list[dict]
    approval: dict | None


def initial_state(query, timeout=TIMEOUT):
    return {"messages":[HumanMessage(content=query)], "status":"running", "step_count":0,
            "deadline":time.time()+timeout, "seen_calls":[], "tool_results":[], "trace":[], "approval":None}


def build_react(tools, model=None, checkpointer=None, max_steps=MAX_STEPS, hitl=False):
    model = model if model is not None else create_model()
    bound = model.bind_tools(tools)
    by_name = {t.name:t for t in tools}
    system = SystemMessage(content=(
        "Ти асистент аналізу реального набору Iris зі sklearn. Відповідай українською без емодзі. "
        "Для фактичних розмірів і вимірювань використовуй dataset_summary або group_statistics. "
        "Для визначень статистичних понять використовуй search_knowledge. "
        "Для створення звіту використовуй save_report лише за запитом. Для видалення — delete_report "
        "лише за явним запитом та з підтвердженням оператора. Не вигадуй чисел. "
        "Викликай не більше одного інструмента за повідомлення. Після отримання потрібних "
        "результатів сформуй коротку відповідь; не повторюй той самий tool. "
        "Якщо користувач питає про попередню відповідь, використай історію."
    ))

    def event(state, node, **data):
        return state["trace"] + [{"node":node, "step":state["step_count"],
                                  "timestamp":time.time(), **data}]

    def stop(state, status, text):
        return {"status":status, "messages":[AIMessage(content=text)],
                "trace":event(state,"stop",status=status,message=text)}

    # Кожен LLM-виклик обмежено лімітом часу та кількістю ітерацій.
    def agent(state):
        if state["step_count"] >= max_steps:
            return stop(state,"max_steps","Досягнуто ліміту кроків.")
        if time.time() >= state["deadline"]:
            return stop(state,"timeout","Досягнуто тайм-ауту.")
        idx = state["step_count"]+1
        try:
            response = call_model(bound,[system]+state["messages"],state["deadline"])
        except TimeoutError:
            return {"step_count":idx, **stop(state,"timeout","Досягнуто тайм-ауту.")}
        except Exception as exc:
            return {"step_count":idx, **stop(state,"error",f"Помилка LLM: {type(exc).__name__}")}
        calls = response.tool_calls
        trace = event(state,"agent",step=idx,output=message_text(response),tool_calls=calls)
        if response.invalid_tool_calls or len(calls)>1:
            return {"step_count":idx,"status":"error","trace":trace,
                    "messages":[AIMessage(content="Некоректний виклик інструмента.")]}
        if not calls:
            return {"step_count":idx,"status":"completed","messages":[response],"trace":trace}
        call = calls[0]
        signature = json.dumps([call["name"],call["args"]],sort_keys=True,ensure_ascii=False)
        seen = state["seen_calls"]+[signature]
        if len(seen)>=3 and len(set(seen[-3:]))==1:
            return {"step_count":idx,"status":"loop_detected","seen_calls":seen,
                    "messages":[AIMessage(content="Виявлено повторні виклики.")],
                    "trace":trace+[{"node":"stop","step":idx,"timestamp":time.time(),"status":"loop_detected"}]}
        return {"step_count":idx,"messages":[response],"trace":trace,"seen_calls":seen}

    def run_tool(state, risky=False):
        call = state["messages"][-1].tool_calls[0]
        name,args = call["name"],call["args"]
        executed = False
        if time.time()>=state["deadline"]:
            output=error("Тайм-аут")
            status="timeout"
        elif risky and (not state.get("approval") or state["approval"].get("call_id")!=call["id"]
                        or state["approval"].get("approved") is not True):
            output=error("Оператор відхилив видалення")
            status="rejected"
        elif name not in by_name or (name=="delete_report" and not risky):
            output=error("Недозволений інструмент")
            status="running"
        else:
            try:
                output=by_name[name].invoke(args)
                executed=True
            except Exception as exc:
                output=error(f"{type(exc).__name__}: {exc}")
            status="completed" if risky and json.loads(output)["status"]=="success" else ("error" if risky else "running")
        record={"name":name,"args":args,"result":json.loads(output),"executed":executed}
        messages=[ToolMessage(content=output,tool_call_id=call["id"],name=name)]
        if risky or status=="timeout":
            messages.append(AIMessage(content=output))
        return {"messages":messages,"tool_results":state["tool_results"]+[record],
                "trace":event(state,"risky_tool" if risky else "tools",**record),
                "status":status,"approval":None}

    def router(state):
        if state["status"]!="running":
            return END
        name=state["messages"][-1].tool_calls[0]["name"]
        return "risky_tool" if hitl and name=="delete_report" else "tools"

    graph=StateGraph(ReactState)
    graph.add_node("agent",agent)
    graph.add_node("tools",run_tool)
    graph.add_edge(START,"agent")
    routes={"tools":"tools",END:END}
    if hitl:
        graph.add_node("risky_tool",lambda state: run_tool(state,True))
        graph.add_edge("risky_tool",END)
        routes["risky_tool"]="risky_tool"
    graph.add_conditional_edges("agent",router,routes)
    graph.add_conditional_edges("tools",lambda s: "agent" if s["status"]=="running" else END,
                                {"agent":"agent",END:END})
    return graph.compile(checkpointer=checkpointer,interrupt_before=["risky_tool"] if hitl else None)


def resume_decision(app,config,approved):
    # Перевіряємо конкретний збережений виклик; підтвердження не переноситься на інший.
    snapshot=app.get_state(config)
    if snapshot.next!=("risky_tool",):
        raise ValueError("Немає призупиненої ризикової операції")
    call=snapshot.values["messages"][-1].tool_calls[0]
    app.update_state(config,{"approval":{"call_id":call["id"],"approved":approved is True},
                             "deadline":time.time()+TIMEOUT},as_node="agent")
    return app.invoke(None,config)
