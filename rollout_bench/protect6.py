"""Optional two-turn experiment on vLLM 0.12.0. Change only free-list order.

The base scheduler and the modified arm share one process, one pool, and
identical measurements. Per-window enablement is read once at a salt boundary.
No evicted block, nonzero reference, hash table, or active sequence is edited.
"""
from __future__ import annotations

from pathlib import Path
import os


class Pending:
    def __init__(self):
        self.histories=[]
        self.resumed=set()

    def start(self,request):
        prompt=request.prompt_token_ids or []
        for j,(_,history,_) in enumerate(self.histories):
            if len(prompt)>=len(history) and tuple(prompt[:len(history)])==history:
                self.resumed.add(request.request_id)
                self.histories.pop(j)
                break

    def finish(self,request,blocks,step):
        if request.request_id in self.resumed:
            self.resumed.remove(request.request_id)
            return 2
        ids=tuple(request.all_token_ids)
        full=max(0,(len(ids)-1)//16)
        versions=[(b.block_id,b.block_hash) for b in blocks[:full]]
        self.histories.append((step,ids,versions))
        return 1

    def reorder(self,queue,step,enabled):
        self.histories[:]=[h for h in self.histories if step-h[0]<=2048]
        priority={}
        for first,_,versions in self.histories:
            # A chain that lost its root cannot hit at deeper positions.
            # Check live or free versions before considering each successor.
            for depth,(slot,h) in enumerate(versions):
                if h is None or self.blocks[slot].block_hash!=h:
                    break
                k=(slot,h)
                count,_,_=priority.get(k,(0,0,0))
                priority[k]=(count+1,-depth,-first)
        before=queue.num_free_blocks
        free=queue.get_all_free_blocks()
        old=[b.block_id for b in free]
        ordered=[b for b in free if (b.block_id,b.block_hash) in priority]
        if enabled:
            ordered.sort(key=lambda b:priority[b.block_id,b.block_hash])
            for block in ordered:
                if block.ref_cnt:
                    raise RuntimeError("Live block on free list")
                queue.remove(block)
                queue.append(block)
        new=[b.block_id for b in queue.get_all_free_blocks()]
        if (before!=queue.num_free_blocks or before!=len(old) or before!=len(set(old))
                or sorted(old)!=sorted(new)):
            raise RuntimeError("Changed free capacity")
        return dict(enabled=enabled,free=before,pending=len(self.histories),
                    changed_positions=sum(i!=j for i,j in zip(old,new)),
                    head_changed=int(old[:1]!=new[:1]),
                    eligible=len(ordered),moved=len(ordered) if enabled else 0)


class _Hooks:
    def add_request(self,request):
        if self._slot_salt!=request.cache_salt:
            self._history6=Pending()
            self._history6.blocks=self._pool.blocks
            switch=Path(os.environ["ROLLOUT_LIVE_FILE"]).with_name("protect")
            self._enabled6=switch.exists()
        self._history6.start(request)
        return super().add_request(request)

    def _free_request(self,request):
        blocks=self.kv_cache_manager.get_blocks(request.request_id).blocks[0]
        self._turn6=self._history6.finish(request,blocks,self._iteration)
        return super()._free_request(request)

    def _emit(self,event,**fields):
        if event=="done":
            fields["guard6"]=dict(turn=self._turn6,**self._history6.reorder(
                self._pool.free_block_queue,self._iteration,self._enabled6))
        return super()._emit(event,**fields)


def __getattr__(name):
    if name!="GuardedScheduler":
        raise AttributeError(name)
    from .probe5 import LiveScheduler

    class GuardedScheduler(_Hooks,LiveScheduler):
        """Apply soft protection only after returning blocks to vLLM."""

    GuardedScheduler.__qualname__=name
    globals()[name]=GuardedScheduler
    return GuardedScheduler
