"""
PACE: Pricing-Aware Cluster Engine
BFD pre-sort + IAUP scoring + Topology-Aware Patience mechanism
"""

from typing import List, Dict
from core.task import Task
from .pollux import PolluxScheduler
from config.config import default_simulator_config


class PACEScheduler(PolluxScheduler):
    """
    PACE 调度器：BFD 预排序 + 干扰感知单位定价 (IAUP) + 拓扑感知耐心机制
    """

    def __init__(
        self, cluster, alpha=0.5, patience_threshold=1.1, starvation_limit=2000.0
    ):
        super().__init__(cluster, alpha=alpha)
        self.patience_threshold = patience_threshold
        self.starvation_limit = starvation_limit
        self.sharing_penalty_map = default_simulator_config.sharing_penalty_map

    def _get_sharing_penalty(self, gpu_id: str) -> float:
        """预测将任务分配给该 GPU 后的共享效率系数 η(k)"""
        gpu = self.cluster.get_gpu(gpu_id)
        if not gpu:
            return 1.0

        new_count = len(gpu.running_tasks) + 1
        return self.sharing_penalty_map.get(
            new_count,
            self.sharing_penalty_map.get(max(self.sharing_penalty_map.keys()), 1.0),
        )

    def _get_resource_cost(self, gpu_id: str) -> float:
        """C_urc(g, k) = 1 / (k × η(k))，用于 BFD 内部 GPU 排序"""
        gpu = self.cluster.get_gpu(gpu_id)
        if not gpu:
            return 1.0

        new_count = len(gpu.running_tasks) + 1
        efficiency = self._get_sharing_penalty(gpu_id)

        if efficiency <= 1e-6:
            return float("inf")

        return 1.0 / (efficiency * new_count)

    def schedule(
        self, pending_tasks: List[Task], current_time: float
    ) -> Dict[str, List[str]]:
        allocations = {}

        # BFD 预排序：优先调度大任务（内存需求高、GPU 数多），防止碎片化
        sorted_pending_tasks = sorted(
            pending_tasks,
            key=lambda t: (-t.memory_per_gpu, -t.num_gpus, t.submission_time),
        )

        for task in sorted_pending_tasks:
            if task.status.value != "pending":
                continue

            max_n = task.num_gpus
            min_n = 1

            valid_candidates = []   # 拓扑惩罚满足阈值的候选
            all_candidates = []     # 全部候选（用于饥饿保底）

            available_gpus = [
                g
                for g in self.cluster.get_all_gpus()
                if g.can_allocate(task.memory_per_gpu)
            ]

            if len(available_gpus) < min_n:
                continue

            for n in range(min_n, min(max_n, len(available_gpus)) + 1):
                # 单机架候选：在各机架内按 C_urc 升序选 n 个 GPU
                rack_candidates = []
                for rack in self.cluster.racks:
                    rack_gpus = [
                        g.gpu_id
                        for g in rack.get_available_gpus()
                        if g.can_allocate(task.memory_per_gpu)
                    ]
                    if len(rack_gpus) >= n:
                        sorted_gpus = sorted(
                            rack_gpus, key=lambda g: self._get_resource_cost(g)
                        )
                        rack_candidates.append(sorted_gpus[:n])

                # 跨机架候选：全局按 C_urc 升序选 n 个 GPU
                global_gpus = sorted(
                    available_gpus, key=lambda g: self._get_resource_cost(g.gpu_id)
                )
                global_candidate = [g.gpu_id for g in global_gpus[:n]]

                for alloc in rack_candidates + [global_candidate]:
                    topo_penalty = self.cluster.calculate_penalty(alloc)

                    # 均摊简化模型：各 GPU 效率独立，取平均值，与模拟器对齐
                    etas = [self._get_sharing_penalty(gid) for gid in alloc]
                    avg_eta = sum(etas) / len(etas)
                    if avg_eta <= 1e-6:
                        continue

                    # IAUP 总代价：C_total = P_topo / avg(η)
                    total_cost = topo_penalty / avg_eta
                    score = (n ** self.alpha) / total_cost

                    candidate_info = {
                        "allocation": alloc,
                        "n": n,
                        "score": score,
                        "topo_penalty": topo_penalty,
                    }

                    all_candidates.append(candidate_info)

                    # 耐心机制：只对跨机架拓扑惩罚进行等待
                    if topo_penalty <= self.patience_threshold:
                        valid_candidates.append(candidate_info)

            # 决策：优先选拓扑合规的最高分候选
            selected_candidate = None

            if valid_candidates:
                selected_candidate = max(valid_candidates, key=lambda x: x["score"])
            else:
                wait_time = current_time - task.submission_time
                if wait_time > self.starvation_limit:
                    # 饥饿超时，强制分配
                    if all_candidates:
                        selected_candidate = max(
                            all_candidates, key=lambda x: x["score"]
                        )

            if selected_candidate:
                if self.allocate(task, selected_candidate["allocation"]):
                    allocations[task.task_id] = selected_candidate["allocation"]

        return allocations
