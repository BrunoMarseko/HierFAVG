import socket
import threading
import struct
import pytest
import torch
from src.core.learning import aggregate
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

@pytest.mark.parametrize('clients,edges',[(4,2),(5,2),(8,2),(6,3),(8,4),(4,4),(4,1)])
def test_slow_clients_are_spread_over_edges(clients,edges):
    slow=[sum(is_slow(c,edges) for c in range(e,clients,edges)) for e in range(edges)]
    assert max(slow)-min(slow)<=1
    assert clients//2<=sum(slow)<=(clients+1)//2

# Unequal sample counts and distinct models, so a lost or repeated client changes the average.
WEIGHTS=[100,1,30,7,50,12]
MODELS=[1.,2.,4.,8.,16.,32.]

def fake_edge(modes,executed):
    """Edge stand-in that follows modes per request and repeats the last one.

    Every mode logs its clients as executed: 'ok' answers, 'crash' disconnects without
    answering and 'hang' keeps the connection open without answering.
    """
    server=socket.create_server(('127.0.0.1',0)); held=[]; modes=list(modes)
    def loop():
        while True:
            conn,_=server.accept(); request,_=receive(conn)
            mode=modes.pop(0) if len(modes)>1 else modes[0]
            ids=[c for c,_ in request['children']]; executed.extend(ids)
            if mode=='hang': held.append(conn); continue
            if mode=='ok':
                weights=[WEIGHTS[c] for c in ids]
                state=aggregate([{'w':torch.tensor([MODELS[c]])} for c in ids],weights)
                send(conn,{'state':state,'weight':sum(weights),'edge_bytes':0,'clients':ids})
            conn.close()
    threading.Thread(target=loop,daemon=True).start()
    return server.getsockname()

def cloud_round(modes,groups,timeout=5):
    executed=[]; edges=[fake_edge(m,executed) for m in modes]
    call=lambda:edge_round({'step':1},groups,edges,[f'c{i}' for i in range(6)],timeout)
    return call,executed

def check_aggregate(replies,clients):
    accepted=[c for r,_ in replies for c in r['clients']]
    assert sorted(accepted)==sorted(clients)
    result=aggregate([r['state'] for r,_ in replies],[r['weight'] for r,_ in replies])
    expected=sum(WEIGHTS[c]*MODELS[c] for c in clients)/sum(WEIGHTS[c] for c in clients)
    assert torch.allclose(result['w'],torch.tensor([expected]))

@pytest.mark.parametrize('mode',['crash','hang'])
def test_edge_failure_with_unequal_samples(mode):
    groups={0:[0,2],1:[1,3]}
    call,executed=cloud_round([['ok'],[mode]],groups,timeout=1)
    replies,stats=call()
    check_aggregate(replies,range(4))
    # Exactly-once aggregation, but clients 1 and 3 were executed twice.
    assert sorted(executed)==[0,1,1,2,3,3]
    assert groups=={0:[0,2,1,3]}
    assert stats['recovery_seconds']>0 and stats['failed_cloud_bytes']>0
    assert stats['detection_seconds']>=(.9 if mode=='hang' else 0)
    replies,stats=call()
    check_aggregate(replies,range(4))
    assert len(replies)==1 and not any(stats.values())

def test_second_edge_fails_during_recovery():
    # Edge 0 fails at once. Edge 1 delivers clients 1 and 4, then fails while redoing client 0.
    groups={0:[0,3],1:[1,4],2:[2,5]}
    call,executed=cloud_round([['crash'],['ok','crash'],['ok']],groups)
    replies,_=call()
    check_aggregate(replies,range(6))
    # Clients 1 and 4 move to edge 2 for later rounds but are not redone in this one.
    assert list(groups)==[2] and sorted(groups[2])==list(range(6))
    assert [executed.count(c) for c in range(6)]==[3,1,1,2,1,1]

def test_two_edges_fail_together():
    groups={0:[0,3],1:[1,4],2:[2,5]}
    call,_=cloud_round([['crash'],['crash'],['ok']],groups)
    check_aggregate(call()[0],range(6))

@pytest.mark.parametrize('modes',[[['crash'],['crash'],['crash']],[['crash'],['ok','crash'],['ok','crash']]])
def test_all_edges_fail(modes):
    call,_=cloud_round(modes,{0:[0,3],1:[1,4],2:[2,5]})
    with pytest.raises(RuntimeError,match='No live edges'): call()

def test_wrong_clients_in_reply_are_rejected():
    server=serve_once(lambda:{'state':{},'weight':1,'edge_bytes':0,'clients':[0,0]})
    with pytest.raises(RuntimeError,match='unexpected clients'): edge_round({'step':1},{0:[0,1]},[server],['a','b'],5)
