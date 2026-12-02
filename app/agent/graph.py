"""Executor de grafo de estados mínimo e o adaptador opcional para LangGraph.

O agente é um grafo: `decide` (o LLM escolhe) -> `act` (executa a ferramenta com política) -> volta a `decide`,
até `finish`. Os nós são funções puras sobre um estado; quem decide a próxima aresta é o próprio nó.
Isso roda sem dependências (testável sem rede). O mesmo grafo pode ser montado no LangGraph com
`build_langgraph` (dependência opcional): a lógica não muda, só quem a executa.
"""
from __future__ import annotations

from typing import Callable

END = "__end__"
Node = Callable[[object], object]


def run_graph(nodes: dict[str, Node], state, entry: str, max_transitions: int = 20):
    """Executa nó a nó seguindo `state.next`. O limite de transições impede laço infinito."""
    state.next = entry
    for _ in range(max_transitions):
        if state.next == END:
            return state
        state = nodes[state.next](state)
    state.next = END
    state.stopped_by_limit = True
    return state


def build_langgraph(nodes: dict[str, Node], entry: str):
    """Monta os mesmos nós em um StateGraph do LangGraph. Exige `pip install langgraph`."""
    from langgraph.graph import END as LG_END
    from langgraph.graph import StateGraph
    from typing_extensions import TypedDict

    class Box(TypedDict):
        state: object

    def wrap(fn):
        return lambda box: {"state": fn(box["state"])}

    graph = StateGraph(Box)
    for name, fn in nodes.items():
        graph.add_node(name, wrap(fn))
    graph.set_entry_point(entry)
    names = list(nodes)
    for name in names:
        graph.add_conditional_edges(
            name,
            lambda box: box["state"].next,
            {**{n: n for n in names}, END: LG_END},
        )
    return graph.compile()
