import socket
import threading
import struct
import pytest
import torch
from src.distributed.runner import send, receive, exact, rpc_all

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
