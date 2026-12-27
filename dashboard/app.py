from pathlib import Path
import subprocess, sys, uuid, ast, time
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='HierFAVG | Experiment Lab', layout='wide')
st.title('HierFAVG — Distributed Learning Lab')
st.caption('Client–edge–cloud federated learning | MNIST | Recorded and on-demand experiments')
root = Path(__file__).resolve().parents[1] / 'results' / 'metrics'
st.markdown("**Research focus:** Reduce cloud communication while preserving model quality.")
with st.expander("System architecture", expanded=True):
    st.graphviz_chart("digraph { rankdir=TB; Cloud -> Edge1; Cloud -> Edge2; Edge1 -> Client1; Edge1 -> Client3; Edge2 -> Client2; Edge2 -> Client4; }")
    st.caption("Default HierFAVG topology: one cloud, two edges and four clients. FedAvg connects clients directly to the cloud.")
with st.expander("Launch a new distributed experiment"):
    with st.form("launch"):
        a,b,c=st.columns(3)
        algorithm=a.selectbox("Algorithm", ["hierfavg","fedavg"])
        distribution=b.selectbox("Data distribution", ["iid","non-iid"])
        budget=c.selectbox("Local epoch budget", [4,8,20])
        k2=a.selectbox("Edge steps per cloud round", [1,2,4])
        slow=b.number_input("Slow client delay (ms)",0,1000,0,50)
        seed=c.number_input("Random seed",0,100000,42)
        fail_round=a.number_input("Crash Edge 2 in cloud round (0 = never, HierFAVG only)",0,20,0)
        launch=st.form_submit_button("Run experiment")
    if launch:
        k2=k2 if algorithm=="hierfavg" else 1
        name=f"live_{algorithm}_{distribution}_{uuid.uuid4().hex[:8]}"
        output=root / (name+".csv")
        cmd=[sys.executable,"-u","-m","src.distributed.runner","--algorithm",algorithm,"--distribution",distribution,"--rounds",str(budget//k2),"--edge-steps",str(k2),"--slow-ms",str(slow),"--seed",str(seed),"--output",str(output)]
        if algorithm=="hierfavg" and fail_round: cmd+=["--fail-edge","2","--fail-round",str(fail_round)]
        progress=st.progress(0); log=st.empty(); lines=[]
        with subprocess.Popen(cmd,cwd=root.parents[1],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
            for line in proc.stdout:
                lines.append(line.rstrip()); log.code("\n".join(lines[-12:]))
                try:
                    row=ast.literal_eval(line)
                    progress.progress(min(1.0,row["step"]/budget))
                except (ValueError,SyntaxError,TypeError,KeyError): pass
            code=proc.wait()
        if code==0:
            progress.progress(1.0); st.success(f"Completed: {name}")
        else: st.error(f"Experiment failed (exit code {code}). See output above.")

files = sorted(root.glob('*.csv'))
if not files:
    st.warning('No experiment CSV files found.'); st.stop()
selected = st.sidebar.multiselect('Experiments', [p.stem for p in files], default=[p.stem for p in files if p.stem in ('network_fedavg_iid','network_hierfavg_iid')])
if not selected:
    st.info('Select at least one experiment.'); st.stop()
frames = []
for p in files:
    if p.stem in selected:
        df = pd.read_csv(p); df['experiment'] = p.stem; frames.append(df)
df = pd.concat(frames, ignore_index=True).sort_values('step')
df['Accuracy (%)'] = df.accuracy * 100
timings = ['elapsed_seconds']
if 'round_seconds' in df:
    df['training_seconds'] = df.groupby('experiment').round_seconds.cumsum()
    timings.insert(0,'training_seconds')
for key in ('cloud_bytes','client_edge_bytes','total_bytes'):
    df[key.replace('_bytes',' (MB)')] = df[key]/1e6
final = df.groupby('experiment',as_index=False).tail(1)
a,b,c = st.columns(3)
a.metric('Selected experiments',len(selected)); b.metric('Highest final accuracy',f'{final.accuracy.max():.1%}'); c.metric('Largest training budget',int(df.step.max()))
st.subheader('Learning convergence')
a,b = st.columns(2)
a.plotly_chart(px.line(df,x='step',y='Accuracy (%)',color='experiment',markers=True),use_container_width=True)
b.plotly_chart(px.line(df,x='step',y='loss',color='experiment',markers=True),use_container_width=True)
st.subheader('Communication and execution')
a,b = st.columns(2)
a.plotly_chart(px.bar(final,x='experiment',y=['cloud (MB)','client_edge (MB)'],labels={'value':'Successful RPC traffic (MB)','variable':'Link'}),use_container_width=True)
b.plotly_chart(px.bar(final,x='experiment',y=timings,barmode='group',labels={'value':'Seconds','variable':'Metric'}),use_container_width=True)
st.caption('Network CSVs measure the application frames of successful RPCs; training_seconds excludes evaluation, elapsed_seconds includes it; local algorithm CSVs estimate model payloads. Timings exclude process startup. Compare matched training budgets and measurement methods.')
st.dataframe(final,hide_index=True,use_container_width=True)
st.download_button('Download selected results',df.to_csv(index=False),'selected_results.csv','text/csv')
