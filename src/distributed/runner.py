"""Loopback TCP RPC: one process per client and edge, cloud in parent."""
import argparse, csv, hashlib, io, json, multiprocessing as mp, os, platform, socket, struct, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from torch.utils.data import Subset
from src.core.learning import CNN, seed_all, load_data, partition, snapshot, aggregate, train_local, evaluate


ROOT=Path(__file__).resolve().parents[2]


def text_hash(*paths):
    """Hash text files, ignoring line endings so that Git and Windows do not change the result."""
    return hashlib.sha256(b''.join(Path(p).read_bytes().replace(b'\r\n',b'\n') for p in paths)).hexdigest()


def provenance():
    """Identify the code that produced a result."""
    def git(*args):
        try: return subprocess.run(['git',*args],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
        except (OSError,subprocess.CalledProcessError): return None
    changes=git('status','--porcelain','--','src')
    return dict(commit=git('rev-parse','HEAD'),uncommitted_src_changes=None if changes is None else bool(changes),code_sha256=text_hash(ROOT/'src/core/learning.py',ROOT/'src/distributed/runner.py'))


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
    """Return (response, frame bytes). Connection errors carry the request bytes in exc.sent_bytes."""
    sent=0
    try:
        with socket.create_connection(address,timeout=timeout) as sock:
            sock.settimeout(timeout)
            time.sleep(delay/1000); sent=send(sock,request)
            response,received=receive(sock); time.sleep(delay/1000)
    except (OSError,EOFError) as exc:
        exc.sent_bytes=sent; raise
    if 'error' in response: raise RuntimeError(response['error'])
    return response,sent+received


def rpc_all(addresses,request,timeout,delay=0):
    """Call every address concurrently; replies keep the order of addresses."""
    with ThreadPoolExecutor(max_workers=len(addresses)) as pool:
        futures=[pool.submit(rpc,addr,request,timeout,delay) for addr in addresses]
        return [f.result() for f in futures]


def reassign(groups,failed):
    """Remove failed edges from groups; give each orphan to the edge with fewest clients."""
    orphans=[c for e in failed for c in groups.pop(e)]
    if not groups: raise RuntimeError('No live edges left')
    moves={}
    for c in orphans:
        moves[c]=min(groups,key=lambda e:(len(groups[e]),e))
        groups[moves[c]].append(c)
    return moves


def attempt(address,request,timeout,delay):
    """Run one RPC and return (result or exception, seconds until the outcome was known)."""
    started=time.perf_counter()
    try: outcome=rpc(address,request,timeout,delay)
    except Exception as exc: outcome=exc
    return outcome,time.perf_counter()-started


def edge_round(request,groups,edges,clients,timeout,delay=0):
    """Run one cloud round and return (replies, stats).

    groups is the lasting edge-to-clients map; it changes when an edge fails. pending
    holds only the clients whose contribution is still missing in this round, so after a
    failure it can be smaller than groups: clients already accepted are not redone.

    An edge has failed if its connection breaks or it does not answer in time. Its whole
    reply is lost, and the surviving edges redo that work from the same global model.
    This gives exactly-once aggregation, not exactly-once execution: a client may train
    again, but only one reply containing it is accepted. Errors reported by a live edge
    are raised.
    """
    pending={e:list(cs) for e,cs in groups.items()}; expected={c for cs in groups.values() for c in cs}
    accepted=set(); replies=[]; redo_started=None
    stats=dict(detection_seconds=0.,recovery_seconds=0.,failed_cloud_bytes=0)
    while pending:
        with ThreadPoolExecutor(max_workers=len(pending)) as pool:
            futures={e:pool.submit(attempt,edges[e],{**request,'children':[(c,clients[c]) for c in cs]},timeout,delay) for e,cs in pending.items()}
        failed={}
        for e,f in futures.items():
            outcome,seconds=f.result()
            if isinstance(outcome,(OSError,EOFError)):
                failed[e]=seconds; stats['failed_cloud_bytes']+=outcome.sent_bytes
                print(f'Edge {e+1} failed ({type(outcome).__name__}), detected after {seconds:.2f}s',flush=True)
            elif isinstance(outcome,Exception): raise outcome
            else:
                got=outcome[0]['clients']
                if sorted(got)!=sorted(pending[e]) or accepted&set(got): raise RuntimeError(f'Edge {e+1} returned unexpected clients {got}')
                accepted.update(got); replies.append(outcome)
        if not failed: break
        stats['detection_seconds']+=max(failed.values())
        moves=reassign(groups,failed); redo={}
        for e in failed:
            for c in pending[e]: redo.setdefault(moves[c],[]).append(c)
        for c,e in moves.items(): print(f'Client {c+1} moved to edge {e+1}',flush=True)
        pending=redo
        if redo_started is None: redo_started=time.perf_counter()
    if accepted!=expected: raise RuntimeError(f'Missing clients {sorted(expected-accepted)}')
    if redo_started is not None: stats['recovery_seconds']=time.perf_counter()-redo_started
    return replies,stats


def is_slow(client,edges):
    """Pick about half of the clients, spread over the edges (client i starts on edge i%edges)."""
    return (client//edges+client%edges)%2==1


def worker(kind,index,args,ready):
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
                        time.sleep(args.slow_ms/1000 if is_slow(index,args.edges) else 0)
                        state=train_local(state,data,args.client_device,epochs=args.local_epochs,lr=args.lr,seed=args.seed+step)
                        weight=len(data)
                    else:
                        for k in range(args.edge_steps):
                            replies=[]
                            for result,n in rpc_all([addr for _,addr in req['children']],{'state':state,'step':step*args.edge_steps+k},args.timeout,args.edge_delay_ms):
                                replies.append(result); edge_bytes+=n
                            weight=sum(r['weight'] for r in replies)
                            state=aggregate([r['state'] for r in replies],[r['weight'] for r in replies])
                            if index+1==args.fail_edge and step==args.fail_round:
                                # Injected fault: the first edge step is done but its result is lost.
                                if args.fail_mode=='crash': os._exit(1)
                                while True: time.sleep(1)
                    send(conn,{'state':state,'weight':weight,'edge_bytes':edge_bytes,'clients':[c for c,_ in req.get('children',[])]})
                except Exception as exc:
                    try: send(conn,{'error':str(exc)})
                    except OSError: pass


def run(a):
    source=provenance()
    torch.set_num_threads(1); seed_all(a.seed)
    _,test=load_data(); test=Subset(test,range(min(a.test_samples,len(test))))
    state=snapshot(CNN()); ctx=mp.get_context('spawn'); processes=[]; addresses=[]
    def start(kind,i):
        parent,child=ctx.Pipe(False); p=ctx.Process(target=worker,args=(kind,i,a,child)); p.start(); child.close(); processes.append(p)
        try:
            if not parent.poll(a.timeout): raise TimeoutError(f'{kind} {i} startup')
            addr=parent.recv(); addresses.append(addr); return addr
        finally: parent.close()
    try:
        clients=[start('client',i) for i in range(a.clients)]
        edges=[start('edge',i) for i in range(a.edges)] if a.algorithm=='hierfavg' else []
        groups={e:list(range(e,a.clients,a.edges)) for e in range(len(edges))}
        rows=[]; cloud=edge=failed_cloud=0; none=dict(detection_seconds=0.,recovery_seconds=0.,failed_cloud_bytes=0); t=time.perf_counter()
        def record(r,round_seconds=0.,stats=none):
            step=r*a.local_epochs*(a.edge_steps if edges else 1)
            row=dict(algorithm=a.algorithm,distribution=a.distribution,seed=a.seed,step=step,**evaluate(state,test,a.device),elapsed_seconds=time.perf_counter()-t,client_edge_bytes=edge,cloud_bytes=cloud,total_bytes=edge+cloud,failed_cloud_bytes=failed_cloud,measurement='successful_rpc_frames',round_seconds=round_seconds,detection_seconds=stats['detection_seconds'],recovery_seconds=stats['recovery_seconds'],live_edges=len(groups))
            rows.append(row); print(row,flush=True)
        record(0)
        for r in range(1,a.rounds+1):
            began=time.perf_counter(); stats=none; request={'state':state,'step':r}
            if edges: results,stats=edge_round(request,groups,edges,clients,a.failure_timeout or a.timeout,a.cloud_delay_ms)
            else: results=rpc_all(clients,request,a.timeout,a.cloud_delay_ms)
            failed_cloud+=stats['failed_cloud_bytes']; cloud+=sum(n for _,n in results); edge+=sum(x['edge_bytes'] for x,_ in results)
            state=aggregate([x['state'] for x,_ in results],[x['weight'] for x,_ in results])
            record(r,time.perf_counter()-began,stats)
        path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        meta=dict(config={**vars(a),'output':path.name},csv_sha256=text_hash(path),python=platform.python_version(),torch=str(torch.__version__),platform=platform.platform(),cpu_count=os.cpu_count(),**source)
        path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
        print('Saved:',path)
    finally:
        for addr in reversed(addresses):
            try: rpc(addr,{'stop':True},2)
            except Exception: pass
        for p in processes:
            p.join(2)
            if p.is_alive(): p.terminate(); p.join()


def parse(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('--algorithm',choices=['fedavg','hierfavg'],required=True); p.add_argument('--distribution',choices=['iid','non-iid'],default='iid')
    for name,default in [('clients',4),('edges',2),('samples',4096),('test-samples',1000),('rounds',4),('edge-steps',2),('local-epochs',1),('seed',42),('fail-edge',0),('fail-round',1)]: p.add_argument('--'+name,type=int,default=default)
    for name,default in [('lr',.01),('timeout',120),('cloud-delay-ms',20),('edge-delay-ms',2),('slow-ms',0),('failure-timeout',0)]: p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--fail-mode',choices=['crash','hang'],default='crash')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--client-device',default='cpu'); p.add_argument('--output',required=True)
    a=p.parse_args(argv)
    if not 1<=a.edges<=a.clients or min(a.samples,a.test_samples,a.rounds,a.edge_steps,a.local_epochs)<1 or a.samples<a.clients or min(a.cloud_delay_ms,a.edge_delay_ms,a.slow_ms,a.failure_timeout,a.fail_edge)<0 or min(a.lr,a.timeout)<=0: p.error('Invalid configuration')
    if a.fail_edge and (a.algorithm!='hierfavg' or a.fail_edge>a.edges or not 1<=a.fail_round<=a.rounds): p.error('Failure injection needs hierfavg, an existing edge (numbered from 1) and an existing round')
    return a

if __name__=='__main__': mp.freeze_support(); run(parse())
