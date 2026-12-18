import time
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from react_agent import build_react, initial_state, call_model, create_model, message_text


class Plan(BaseModel):
    goal: str = Field(description="Ціль користувача")
    steps: list[str] = Field(description="1-4 необхідні кроки, один інструмент на крок")


class ReplanDecision(BaseModel):
    action: Literal["continue","replan","finish"] = Field(description="Рішення щодо залишку плану")
    updated_steps: list[str] | None = Field(default=None,description="Лише невиконані кроки у разі replan")
    reasoning: str = Field(description="Коротке пояснення українською")


class PlanState(TypedDict, total=False):
    query: str
    goal: str
    plan: list[str]
    initial_plan: list[str]
    current_step: int
    results: list[dict]
    decisions: list[dict]
    status: str


def build_plan_agent(tools, model=None, checkpointer=None):
    model=model if model is not None else create_model()
    safe_tools=[t for t in tools if t.name!="delete_report"]
    planner=model.with_structured_output(Plan)
    replanner=model.with_structured_output(ReplanDecision)
    react=build_react(safe_tools,model=model)
    system=SystemMessage(content=(
        "Ти планувальник аналізу реального набору Iris. Українська мова, без емодзі. "
        "Не вигадуй цифри. Дозволені інструменти: "+", ".join(t.name for t in safe_tools)+
        ". Для фактичних статистик використовуй group_statistics, для створення звіту save_report. "
        "Не додавай непотрібних кроків. Видалення виконується лише у зовнішньому HITL-графі."
    ))

    def planner_node(state):
        plan=call_model(planner,[system,HumanMessage(content=f"Запит: {state['query']}\n"
                   "Склади 1-4 кроки, кожен з одним tool та відомими параметрами.")],time.time()+120)
        if not 1<=len(plan.steps)<=4:
            raise ValueError("План має містити від 1 до 4 кроків")
        return {"goal":plan.goal,"plan":plan.steps,"initial_plan":plan.steps,"current_step":0,
                "results":[],"decisions":[],"status":"running"}

    # Кожен крок виконує вкладений ReAct-граф, а не окремий прямий виклик tool.
    def executor_node(state):
        idx=state["current_step"]
        query=(f"Виконай лише крок: {state['plan'][idx]}\n"
               f"Початкове завдання: {state['query']}\nПопередні результати: {state['results']}\n"
               "Не виконуй інші кроки початкового запиту.")
        result=react.invoke(initial_state(query),{"recursion_limit":30})
        record={"step":idx+1,"instruction":state["plan"][idx],"status":result["status"],
                "answer":message_text(result["messages"][-1]),"tool_results":result["tool_results"],
                "trajectory":result["trace"]}
        return {"current_step":idx+1,"results":state["results"]+[record]}

    def replanner_node(state):
        idx=state["current_step"]
        decision=call_model(replanner,[system,HumanMessage(content=(
            f"Ціль: {state['goal']}\nПлан: {state['plan']}\nВиконано: {idx}\n"
            f"Результати: {state['results']}\nЗалишок: {state['plan'][idx:]}\n"
            "continue, якщо залишилося потрібне завдання; replan, якщо треба змінити залишок; "
            "finish, якщо ціль досягнута. Не повторюй успішні дії."
        ))],time.time()+120)
        out={"decisions":state["decisions"]+[{"after_step":idx,**decision.model_dump()}]}
        if decision.action=="replan" and decision.updated_steps and idx<8:
            return {**out,"plan":state["plan"][:idx]+decision.updated_steps[:8-idx]}
        if decision.action=="finish" or idx>=len(state["plan"]) or idx>=8:
            ok=all(r["status"]=="completed" for r in state["results"])
            return {**out,"status":"completed" if ok else "partial"}
        return out

    graph=StateGraph(PlanState)
    graph.add_node("planner",planner_node)
    graph.add_node("executor",executor_node)
    graph.add_node("replanner",replanner_node)
    graph.add_edge(START,"planner")
    graph.add_edge("planner","executor")
    graph.add_edge("executor","replanner")
    graph.add_conditional_edges("replanner",lambda s: "executor" if s["status"]=="running" else END,
                                {"executor":"executor",END:END})
    return graph.compile(checkpointer=checkpointer)
