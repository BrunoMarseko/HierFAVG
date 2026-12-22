import socket
import threading
import struct
import pytest
import torch
from src.distributed.runner import send, receive, exact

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
