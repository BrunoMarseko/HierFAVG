import socket
import threading
import struct
import pytest
import torch
from src.distributed.runner import send, receive, exact, rpc_all, reassign, edge_round, is_slow

def test_frame_roundtrip():
    a,b=socket.socketpair()
    with a,b:
        payload={'state':torch.arange(10),'weight':10}
        counts=[]
        t=threading.Thread(target=lambda:counts.append(send(a,payload))); t.start()
        result,n=receive(b); t.join(5)
        assert not t.is_alive() and counts==[n]
        assert torch.equal(result['state'],payload['state']) and result['weight']==10

def test_disconnect():
    a,b=socket.socketpair()
    with b:
        a.close()
        with pytest.raises(EOFError): exact(b,8)

def test_oversized_frame():
    a,b=socket.socketpair()
    with a,b:
        a.sendall(struct.pack('!Q',64*1024*1024+1))
        with pytest.raises(ValueError): receive(b)

def serve_once(reply):
    """Start a one-request server; reply() builds its response."""
    server=socket.create_server(('127.0.0.1',0))
    def handle():
        with server:
            conn,_=server.accept()
            with conn:
                receive(conn); send(conn,reply())
    threading.Thread(target=handle,daemon=True).start()
    return server.getsockname()

def test_rpc_all_is_concurrent_and_ordered():
    # No server replies until all three hold a request, so sequential calls would fail.
    barrier=threading.Barrier(3)
    def make(i):
        def reply():
            try: barrier.wait(5)
            except threading.BrokenBarrierError: return {'error':'calls were sequential'}
            return {'id':i}
        return reply
    addresses=[serve_once(make(i)) for i in range(3)]
    replies=rpc_all(addresses,{'x':1},10)
    assert [r['id'] for r,_ in replies]==[0,1,2]
    assert all(n>0 for _,n in replies)

def test_rpc_all_propagates_errors():
    addresses=[serve_once(lambda:{'ok':True}),serve_once(lambda:{'error':'boom'})]
    with pytest.raises(RuntimeError,match='boom'): rpc_all(addresses,{'x':1},10)

def test_reassign_balances_orphans():
    groups={0:[0,3],1:[1,4],2:[2,5]}
    assert reassign(groups,[1])=={1:0,4:2}
    assert groups=={0:[0,3,1],2:[2,5,4]}
    with pytest.raises(RuntimeError,match='No live edges'): reassign({0:[0]},[0])

def test_slow_clients_are_spread_over_edges():
    assert [[is_slow(c,2) for c in range(e,4,2)].count(True) for e in range(2)]==[1,1]

def fake_edge(mode,served):
    """Edge stand-in: 'ok' answers and logs its children, 'crash' disconnects, 'hang' never answers."""
    server=socket.create_server(('127.0.0.1',0)); held=[]
    def loop():
        while True:
            conn,_=server.accept(); request,_=receive(conn)
            if mode=='hang': held.append(conn); continue
            if mode=='ok':
                served.extend(request['children'])
                send(conn,{'weight':len(request['children']),'edge_bytes':0})
            conn.close()
    threading.Thread(target=loop,daemon=True).start()
    return server.getsockname()

@pytest.mark.parametrize('mode',['crash','hang'])
def test_edge_failure_redoes_each_client_once(mode):
    served=[]; edges=[fake_edge('ok',served),fake_edge(mode,served)]; groups={0:[0,2],1:[1,3]}
    replies,recovery=edge_round({'step':1},groups,edges,['c0','c1','c2','c3'],1)
    assert sorted(served)==['c0','c1','c2','c3']
    assert sum(r['weight'] for r,_ in replies)==4 and recovery>0
    assert groups=={0:[0,2,1,3]}
    replies,recovery=edge_round({'step':2},groups,edges,['c0','c1','c2','c3'],1)
    assert len(replies)==1 and recovery==0
