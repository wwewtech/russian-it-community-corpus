"""
Conversation Thread Builder and DAG Reconstruction for Telegram Chat Exports.
"""

import logging
from collections import defaultdict, deque

from ricc.ingestion.schema import CleanedMessage

logger = logging.getLogger(__name__)


class ThreadDAGBuilder:
    """
    Reconstructs conversational DAGs (Directed Acyclic Graphs) and linear threads from reply chains.
    """

    def __init__(self, max_reply_gap_hours: int = 48, burst_window_minutes: int = 5):
        self.max_reply_gap_hours = max_reply_gap_hours
        self.burst_window_minutes = burst_window_minutes
        # Diagnostics for the most recent build_threads() call.
        self.cycle_edges_removed = 0
        self.orphan_reply_count = 0

    def build_threads(
        self,
        messages: list[CleanedMessage],
        parent_aliases: dict[tuple[int, int], tuple[int, int]] | None = None,
    ) -> tuple[list[CleanedMessage], dict[int, list[CleanedMessage]]]:
        """
        Group messages into threads based on reply_to_id and temporal proximity.
        Assigns thread_id to each message in place and returns both updated messages and threads dictionary.

        ``parent_aliases`` maps a deduplicated-away ``(chat_id, msg_id)``
        to its kept same-chat representative, so a reply whose parent was
        removed by dedup re-links to the representative instead of being
        silently orphaned into a temporal-burst fallback.
        """
        self.cycle_edges_removed = 0
        self.orphan_reply_count = 0
        if not messages:
            return [], {}

        # Index messages by (chat_id, msg_id)
        msg_map: dict[tuple[int, int], CleanedMessage] = {(m.chat_id, m.msg_id): m for m in messages}

        # Parent to children mapping
        children_map: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        parent_map: dict[tuple[int, int], tuple[int, int]] = {}

        # Sort messages by timestamp
        sorted_msgs = sorted(messages, key=lambda m: (m.chat_id, m.unixtime, m.msg_id))

        def resolve_parent(key: tuple[int, int]) -> tuple[int, int] | None:
            """Follow same-chat dedup aliases until a kept message is found."""
            seen: set[tuple[int, int]] = set()
            current = key
            while current not in msg_map and parent_aliases and current in parent_aliases and current not in seen:
                seen.add(current)
                current = parent_aliases[current]
            return current if current in msg_map else None

        # First pass: Link explicit reply_to_id
        for msg in sorted_msgs:
            cur_key = (msg.chat_id, msg.msg_id)
            if msg.reply_to_id:
                parent_key = resolve_parent((msg.chat_id, msg.reply_to_id))
                if parent_key is None:
                    # Explicit parent is gone for good (cross-chat duplicate
                    # or pruned source): counted, not silently temporalised.
                    self.orphan_reply_count += 1
                    continue
                parent_msg = msg_map[parent_key]
                # Check time gap
                time_diff = msg.unixtime - parent_msg.unixtime
                if 0 <= time_diff <= self.max_reply_gap_hours * 3600:
                    children_map[parent_key].append(cur_key)
                    parent_map[cur_key] = parent_key

        # Break reply cycles deterministically: a cycle has no root, so its
        # members would otherwise degrade into the temporal fallback with
        # the loop invisible in every metric. Removing the smallest node's
        # parent edge turns it into the component root.
        for start in list(parent_map):
            path: list[tuple[int, int]] = []
            position: dict[tuple[int, int], int] = {}
            node: tuple[int, int] | None = start
            while node is not None and node in parent_map and node not in position:
                position[node] = len(path)
                path.append(node)
                node = parent_map[node]
            if node is not None and node in position:
                cycle = path[position[node] :]
                victim = min(cycle)
                victim_parent = parent_map.pop(victim)
                siblings = children_map.get(victim_parent, [])
                if victim in siblings:
                    siblings.remove(victim)
                self.cycle_edges_removed += 1

        # Second pass: Cluster reply chains into connected thread components
        visited: set[tuple[int, int]] = set()
        threads: dict[int, list[CleanedMessage]] = defaultdict(list)
        current_thread_id = 1

        # Process roots with explicit replies first
        for msg in sorted_msgs:
            key = (msg.chat_id, msg.msg_id)
            if key in visited:
                continue

            # If message is a root of an explicit reply tree
            if key not in parent_map and key in children_map:
                # Traverse tree in BFS/DFS order
                queue = deque([key])
                thread_nodes: list[CleanedMessage] = []
                while queue:
                    node_key = queue.popleft()
                    if node_key in visited:
                        continue
                    visited.add(node_key)
                    node_msg = msg_map[node_key]
                    node_msg.thread_id = current_thread_id
                    thread_nodes.append(node_msg)
                    for child_key in children_map.get(node_key, []):
                        if child_key not in visited:
                            queue.append(child_key)

                if thread_nodes:
                    # Sort thread nodes chronologically
                    thread_nodes.sort(key=lambda m: m.unixtime)
                    threads[current_thread_id] = thread_nodes
                    current_thread_id += 1

        # Third pass: Group remaining orphan messages into temporal burst threads if they are part of active dialogues
        last_chat_id = None
        last_time = 0
        burst_thread: list[CleanedMessage] = []
        burst_id = current_thread_id

        for msg in sorted_msgs:
            key = (msg.chat_id, msg.msg_id)
            if key in visited:
                # If we hit an already visited tree node, flush current burst
                if len(burst_thread) >= 2:
                    threads[burst_id] = list(burst_thread)
                    for bm in burst_thread:
                        bm.thread_id = burst_id
                    burst_id += 1
                burst_thread = []
                continue

            # Standalone message
            if last_chat_id == msg.chat_id and (msg.unixtime - last_time) <= (self.burst_window_minutes * 60):
                burst_thread.append(msg)
                visited.add(key)
            else:
                if len(burst_thread) >= 2:
                    threads[burst_id] = list(burst_thread)
                    for bm in burst_thread:
                        bm.thread_id = burst_id
                    burst_id += 1
                burst_thread = [msg]
                visited.add(key)

            last_chat_id = msg.chat_id
            last_time = msg.unixtime

        if len(burst_thread) >= 2:
            threads[burst_id] = list(burst_thread)
            for bm in burst_thread:
                bm.thread_id = burst_id
            burst_id += 1

        # Assign unique thread ID for single remaining standalone messages
        for msg in messages:
            if msg.thread_id is None:
                msg.thread_id = burst_id
                threads[burst_id] = [msg]
                burst_id += 1

        logger.info(f"Reconstructed {len(threads)} conversation threads from {len(messages)} messages.")
        if self.cycle_edges_removed:
            logger.warning("Removed %d cyclic reply edge(s) to restore thread roots.", self.cycle_edges_removed)
        if self.orphan_reply_count:
            logger.warning(
                "%d repl(ies) had an explicit parent absent from the kept messages "
                "(orphaned by dedup/pruning); they fell back to temporal grouping.",
                self.orphan_reply_count,
            )
        return messages, threads
