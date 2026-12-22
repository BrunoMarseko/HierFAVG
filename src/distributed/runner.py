"""Loopback TCP RPC: one process per client and edge, cloud in parent."""
import argparse, csv, io, multiprocessing as mp, socket, struct, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from torch.utils.data import Subset
from src.core.learning import CNN, seed_all, load_data, partition, snapshot, aggregate, train_local, evaluate


def exact(sock,n):
    data=bytearray()
    while len(data)<n:
        chunk=sock.recv(n-len(data))
        if not chunk: raise EOFError('Peer disconnected')
        data.extend(chunk)
    return bytes(data)


def send(sock,obj):
    buf=io.BytesIO(); torch.save(obj,buf); payload=buf.getvalue()
    sock.sendall(struct.pack('!Q',len(payload))+payload)
    return len(payload)+8


def receive(sock):
    n=struct.unpack('!Q',exact(sock,8))[0]
    if n>64*1024*1024: raise ValueError('Frame too large')
    return torch.load(io.BytesIO(exact(sock,n)),map_location='cpu',weights_only=True),n+8


def rpc(address,request,timeout,delay=0):
    with socket.create_connection(address,timeout=timeout) as sock:
        sock.settimeout(timeout)
        time.sleep(delay/1000); sent=send(sock,request)
        response,received=receive(sock); time.sleep(delay/1000)
    if 'error' in response: raise RuntimeError(response['error'])
    return response,sent+received


def rpc_all(addresses,request,timeout,delay=0):
    """Call every address concurrently; replies keep the order of addresses."""
    with ThreadPoolExecutor(max_workers=len(addresses)) as pool:
        futures=[pool.submit(rpc,addr,request,timeout,delay) for addr in addresses]
        return [f.result() for f in futures]


def worker(kind,index,args,children,ready):
    torch.set_num_threads(1)
    if kind=='client':
        train,_=load_data(); data=partition(train,args.clients,args.distribution,args.seed,args.samples)[index]
    with socket.socket() as server:
        server.bind(('127.0.0.1',0)); server.listen(); ready.send(server.getsockname()); ready.close()
        while True:
            conn,_=server.accept()
            with conn:
                conn.settimeout(args.timeout)
                try:
                    req,_=receive(conn)
                    if req.get('stop'): send(conn,{'ok':True}); return
                    state=req['state']; step=req['step']; edge_bytes=0
                    if kind=='client':
                        time.sleep(args.slow_ms/1000 if index%2 else 0)
                        state=train_local(state,data,args.client_device,epochs=args.local_epochs,lr=args.lr,seed=args.seed+step)
                        weight=len(data)
                    else:
                        for k in range(args.edge_steps):
                            replies=[]
                            for result,n in rpc_all(children,{'state':state,'step':step*args.edge_steps+k},args.timeout,args.edge_delay_ms):
                                replies.append(result); edge_bytes+=n
                            weight=sum(r['weight'] for r in replies)
                            state=aggregate([r['state'] for r in replies],[r['weight'] for r in replies])
                    send(conn,{'state':state,'weight':weight,'edge_bytes':edge_bytes})
                except Exception as exc:
                    try: send(conn,{'error':str(exc)})
                    except OSError: pass


def run(a):
    torch.set_num_threads(1); seed_all(a.seed)
    _,test=load_data(); test=Subset(test,range(min(a.test_samples,len(test))))
    state=snapshot(CNN()); ctx=mp.get_context('spawn'); processes=[]; addresses=[]
    def start(kind,i,children):
        parent,child=ctx.Pipe(False); p=ctx.Process(target=worker,args=(kind,i,a,children,child)); p.start(); child.close(); processes.append(p)
        try:
            if not parent.poll(a.timeout): raise TimeoutError(f'{kind} {i} startup')
            addr=parent.recv(); addresses.append(addr); return addr
        finally: parent.close()
    try:
        clients=[start('client',i,[]) for i in range(a.clients)]
        targets=clients if a.algorithm=='fedavg' else [start('edge',i,clients[i::a.edges]) for i in range(a.edges)]
        rows=[]; cloud=edge=0; t=time.perf_counter()
        def record(step):
            row=dict(algorithm=a.algorithm,distribution=a.distribution,step=step,**evaluate(state,test,a.device),elapsed_seconds=time.perf_counter()-t,client_edge_bytes=edge,cloud_bytes=cloud,total_bytes=edge+cloud,measurement='tcp_application_frames')
            rows.append(row); print(row,flush=True)
        record(0)
        for r in range(1,a.rounds+1):
            replies=[]
            for result,n in rpc_all(targets,{'state':state,'step':r},a.timeout,a.cloud_delay_ms):
                cloud+=n; edge+=result['edge_bytes']; replies.append(result)
            state=aggregate([x['state'] for x in replies],[x['weight'] for x in replies]); record(r*(a.edge_steps if a.algorithm=='hierfavg' else 1))
        path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print('Saved:',path)
    finally:
        for addr in reversed(addresses):
            try: rpc(addr,{'stop':True},2)
            except Exception: pass
        for p in processes:
            p.join(2)
            if p.is_alive(): p.terminate(); p.join()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--algorithm',choices=['fedavg','hierfavg'],required=True); p.add_argument('--distribution',choices=['iid','non-iid'],default='iid')
    for name,default in [('clients',4),('edges',2),('samples',4096),('test-samples',1000),('rounds',4),('edge-steps',2),('local-epochs',1),('seed',42)]: p.add_argument('--'+name,type=int,default=default)
    for name,default in [('lr',.01),('timeout',120),('cloud-delay-ms',20),('edge-delay-ms',2),('slow-ms',0)]: p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--client-device',default='cpu'); p.add_argument('--output',required=True)
    a=p.parse_args()
    if not 1<=a.edges<=a.clients or min(a.samples,a.test_samples,a.rounds,a.edge_steps,a.local_epochs)<1 or a.samples<a.clients or min(a.cloud_delay_ms,a.edge_delay_ms,a.slow_ms)<0 or min(a.lr,a.timeout)<=0: p.error('Invalid configuration')
    run(a)

if __name__=='__main__': mp.freeze_support(); main()
