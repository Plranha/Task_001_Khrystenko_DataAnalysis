import json
import sqlite3
import time
from pathlib import Path

import pytest
from pydantic import ValidationError
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from tools import (DatasetInput,StatisticsInput,ReportInput,SaveReportInput,
                   dataset_summary,group_statistics,save_report,delete_report)
from knowledge import SearchInput,build_collection,make_search_knowledge
from react_agent import build_react,initial_state,resume_decision


@pytest.mark.parametrize("schema,params",[
    (DatasetInput,{"dataset":"unknown"}),
    (StatisticsInput,{"feature":"missing"}),
    (StatisticsInput,{"feature":"petal length (cm)","species":"rose"}),
    (ReportInput,{"report_id":"../../outside"}),
    (SaveReportInput,{"report_id":"r","feature":"invalid"}),
    (SearchInput,{"query":" "}),
])
def test_invalid_schemas(schema,params):
    with pytest.raises(ValidationError):
        schema.model_validate(params)


def test_valid_schemas():
    assert DatasetInput(dataset="Iris").dataset=="iris"
    assert StatisticsInput(feature="petal length (cm)").species=="all"
    assert ReportInput(report_id="run_1").report_id=="run_1"
    assert SearchInput(query="середнє").query=="середнє"


def test_dataset_summary():
    r=json.loads(dataset_summary.invoke({"dataset":"iris"}))
    assert r["status"]=="success"
    assert r["data"]["rows"]==150 and r["data"]["feature_count"]==4
    assert r["data"]["species_count"]==3


def test_statistics():
    r=json.loads(group_statistics.invoke({"feature":"petal length (cm)","species":"all"}))
    assert r["status"]=="success"
    assert r["data"]["groups"]["setosa"]["mean"]==pytest.approx(1.462)
    assert r["data"]["groups"]["virginica"]["count"]==50


def test_report_tools(tmp_path,monkeypatch):
    monkeypatch.setenv("REPORT_DIR",str(tmp_path))
    r=json.loads(save_report.invoke({"report_id":"report","feature":"petal length (cm)"}))
    assert r["status"]=="success" and (tmp_path/"report.json").exists()
    assert json.loads(save_report.invoke({"report_id":"report","feature":"petal length (cm)"}))["status"]=="error"
    deleted=json.loads(delete_report.invoke({"report_id":"report"}))
    assert deleted["status"]=="success" and not (tmp_path/"report.json").exists()
    assert json.loads(delete_report.invoke({"report_id":"report"}))["status"]=="error"


def test_rag(tmp_path):
    c=build_collection(tmp_path/"chroma")
    result=json.loads(make_search_knowledge(c).invoke({"query":"середнє арифметичне стандартне відхилення"}))
    assert c.count()>=8
    assert result["status"]=="success" and len(result["data"]["documents"])==3
    assert {"mean","std"} & {x["id"] for x in result["data"]["documents"]}


class TestModel:
    __test__=False
    def __init__(self,repeat=False,risky=False):
        self.repeat=repeat
        self.risky=risky
        self.n=0

    def bind_tools(self,tools):
        return self

    def invoke(self,messages):
        self.n+=1
        if not self.repeat and any(isinstance(m,ToolMessage) for m in messages):
            return AIMessage(content="Результат отримано.")
        name="delete_report" if self.risky else "dataset_summary"
        args={"report_id":"report"} if self.risky else {"dataset":"iris"}
        return AIMessage(content="",tool_calls=[{"name":name,"args":args,"id":f"call-{self.n}"}])


def test_react_loop(monkeypatch):
    monkeypatch.setenv("LLM_CALL_DELAY","0")
    app=build_react([dataset_summary],model=TestModel())
    out=app.invoke(initial_state("Розмір Iris"))
    assert out["status"]=="completed" and out["step_count"]==2
    assert out["tool_results"][0]["result"]["data"]["rows"]==150


def test_max_steps(monkeypatch):
    monkeypatch.setenv("LLM_CALL_DELAY","0")
    out=build_react([dataset_summary],model=TestModel(repeat=True),max_steps=1).invoke(initial_state("Iris"))
    assert out["status"]=="max_steps" and out["step_count"]==1


def test_loop_detection(monkeypatch):
    monkeypatch.setenv("LLM_CALL_DELAY","0")
    out=build_react([dataset_summary],model=TestModel(repeat=True)).invoke(initial_state("Iris"))
    assert out["status"]=="loop_detected" and len(out["tool_results"])==2


def test_timeout(monkeypatch):
    monkeypatch.setenv("LLM_CALL_DELAY","0")
    out=build_react([dataset_summary],model=TestModel()).invoke(initial_state("Iris",timeout=0))
    assert out["status"]=="timeout"


@pytest.mark.parametrize("approved",[True,False])
def test_hitl(tmp_path,monkeypatch,approved):
    monkeypatch.setenv("LLM_CALL_DELAY","0")
    monkeypatch.setenv("REPORT_DIR",str(tmp_path))
    save_report.invoke({"report_id":"report","feature":"petal length (cm)"})
    db=tmp_path/"agent.db"
    cfg={"configurable":{"thread_id":"test"}}
    with sqlite3.connect(db,check_same_thread=False) as conn:
        app=build_react([delete_report],model=TestModel(risky=True),checkpointer=SqliteSaver(conn),hitl=True)
        app.invoke(initial_state("видали звіт"),cfg)
        assert app.get_state(cfg).next==("risky_tool",)
        assert (tmp_path/"report.json").exists()
        result=resume_decision(app,cfg,approved)
        assert result["status"]==("completed" if approved else "rejected")
        assert (tmp_path/"report.json").exists() is (not approved)


def test_timeout_during_llm(monkeypatch):
    monkeypatch.setenv("LLM_CALL_DELAY","0")
    class SlowModel(TestModel):
        def invoke(self,messages):
            time.sleep(1)
            return super().invoke(messages)
    app=build_react([dataset_summary],model=SlowModel())
    start=time.monotonic()
    out=app.invoke(initial_state("Iris",timeout=0.10))
    assert out["status"]=="timeout"
    assert out["tool_results"]==[]
    assert time.monotonic()-start<0.8
