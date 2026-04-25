"""基于边标签传播（Edge Label Propagation）的社群发现实现。

核心思想：
1. 每条边在初始化时拥有唯一标签。
2. 在迭代过程中，每条边根据其“邻接边”（共享一个端点的边）中最常见的标签更新自己的标签。
3. 收敛后，拥有相同标签且连通的边集合构成一个边社群。
4. 节点可以从边社群中诱导出来，允许节点属于多个社群（重叠社群）。

本实现不依赖第三方库，适合在小到中等规模图上直接使用。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import random
from typing import Dict, Iterable, List, Set, Tuple

Node = int
Edge = Tuple[Node, Node]


@dataclass
class CommunityResult:
    """社群检测结果。"""

    edge_communities: Dict[int, Set[Edge]]
    node_communities: Dict[int, Set[Node]]
    edge_labels: Dict[Edge, int]
    iterations: int


class EdgeLabelPropagation:
    """边标签传播社群发现。"""

    def __init__(
        self,
        max_iter: int = 100,
        seed: int | None = None,
        min_support: int = 1,
    ) -> None:
        """初始化算法参数。

        Args:
            max_iter: 最大迭代次数。
            seed: 随机种子，用于复现实验。
            min_support: 边社群最小边数，小于该值的社群将被过滤。
        """
        if max_iter <= 0:
            raise ValueError("max_iter 必须大于 0")
        if min_support <= 0:
            raise ValueError("min_support 必须大于 0")

        self.max_iter = max_iter
        self.min_support = min_support
        self._random = random.Random(seed)

    @staticmethod
    def _normalize_edge(u: Node, v: Node) -> Edge:
        """将无向边标准化为 (min, max) 表示。"""
        return (u, v) if u <= v else (v, u)

    def _build_graph(self, edges: Iterable[Edge]) -> Tuple[List[Edge], Dict[Node, Set[Node]]]:
        """根据边列表构建标准化边集和邻接表。"""
        normalized_edges: Set[Edge] = set()
        adj: Dict[Node, Set[Node]] = defaultdict(set)

        for u, v in edges:
            if u == v:
                # 忽略自环以避免传播偏置
                continue
            e = self._normalize_edge(u, v)
            normalized_edges.add(e)
            adj[e[0]].add(e[1])
            adj[e[1]].add(e[0])

        return list(normalized_edges), adj

    @staticmethod
    def _edge_neighbors(target: Edge, incident_edges: Dict[Node, Set[Edge]]) -> Set[Edge]:
        """获取与目标边共享端点的邻接边。"""
        u, v = target
        return (incident_edges[u] | incident_edges[v]) - {target}

    def _build_incident_edges(self, edges: List[Edge]) -> Dict[Node, Set[Edge]]:
        """建立节点到其关联边的映射。"""
        incident_edges: Dict[Node, Set[Edge]] = defaultdict(set)
        for e in edges:
            incident_edges[e[0]].add(e)
            incident_edges[e[1]].add(e)
        return incident_edges

    def _majority_label(
        self,
        edge: Edge,
        labels: Dict[Edge, int],
        incident_edges: Dict[Node, Set[Edge]],
        node_degree: Dict[Node, int],
    ) -> int:
        """按邻接边标签投票得到目标边的新标签。

        这里使用简单度归一加权：
        - 与目标边共享端点 x 的邻接边，投票权重为 1 / degree(x)
        - 减轻高度节点对传播的支配。
        """
        neighbors = self._edge_neighbors(edge, incident_edges)
        if not neighbors:
            return labels[edge]

        u, v = edge
        votes: Dict[int, float] = defaultdict(float)

        for ne in neighbors:
            # 判断是通过哪个端点连接，给对应权重
            shared_weight = 0.0
            if u in ne:
                shared_weight += 1.0 / max(node_degree[u], 1)
            if v in ne:
                shared_weight += 1.0 / max(node_degree[v], 1)
            votes[labels[ne]] += shared_weight

        max_score = max(votes.values())
        candidates = [label for label, score in votes.items() if score == max_score]

        # 平票时优先保持原标签，否则随机选一个
        current = labels[edge]
        if current in candidates:
            return current
        return self._random.choice(candidates)

    def fit(self, edges: Iterable[Edge]) -> CommunityResult:
        """执行边标签传播并返回社群结果。"""
        edge_list, adj = self._build_graph(edges)
        if not edge_list:
            return CommunityResult({}, {}, {}, 0)

        incident_edges = self._build_incident_edges(edge_list)
        node_degree = {node: len(neis) for node, neis in adj.items()}

        # 每条边初始化一个唯一标签
        labels: Dict[Edge, int] = {e: idx for idx, e in enumerate(edge_list)}

        iterations = 0
        for it in range(1, self.max_iter + 1):
            changed = False
            worklist = edge_list[:]
            self._random.shuffle(worklist)

            for e in worklist:
                new_label = self._majority_label(e, labels, incident_edges, node_degree)
                if new_label != labels[e]:
                    labels[e] = new_label
                    changed = True

            iterations = it
            if not changed:
                break

        # 聚合边社群
        label_to_edges: Dict[int, Set[Edge]] = defaultdict(set)
        for e, lbl in labels.items():
            label_to_edges[lbl].add(e)

        # 过滤过小社群
        edge_communities: Dict[int, Set[Edge]] = {}
        cid = 0
        for _, comm_edges in label_to_edges.items():
            if len(comm_edges) >= self.min_support:
                edge_communities[cid] = comm_edges
                cid += 1

        # 从边社群诱导节点社群（可重叠）
        node_communities: Dict[int, Set[Node]] = {}
        for community_id, comm_edges in edge_communities.items():
            nodes: Set[Node] = set()
            for u, v in comm_edges:
                nodes.add(u)
                nodes.add(v)
            node_communities[community_id] = nodes

        return CommunityResult(
            edge_communities=edge_communities,
            node_communities=node_communities,
            edge_labels=labels,
            iterations=iterations,
        )


def demo() -> None:
    """示例：两团结构通过桥接边连接。"""
    edges = [
        (1, 2),
        (2, 3),
        (1, 3),
        (3, 4),  # bridge
        (4, 5),
        (5, 6),
        (4, 6),
        (6, 7),
        (7, 8),
        (6, 8),
    ]

    model = EdgeLabelPropagation(max_iter=100, seed=42, min_support=2)
    result = model.fit(edges)

    print(f"迭代次数: {result.iterations}")
    for cid, comm_edges in result.edge_communities.items():
        print(f"边社群 {cid}: {sorted(comm_edges)}")
        print(f"节点社群 {cid}: {sorted(result.node_communities[cid])}")


if __name__ == "__main__":
    demo()
