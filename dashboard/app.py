from pathlib import Path
import ast, re, subprocess, sys, uuid
import pandas as pd
import plotly.express as px
import streamlit as st

project = str(Path(__file__).resolve().parents[1])
if project not in sys.path: sys.path.insert(0, project)
from dashboard import auth

st.set_page_config(page_title='HierFAVG | Experiment Lab', layout='wide')
auth.require_login(st)  # nothing below runs without a valid login
st.title('HierFAVG — Distributed Learning Lab')
st.caption('Client–edge–cloud federated learning | MNIST | Recorded and on-demand experiments')
results = Path(__file__).resolve().parents[1] / 'results'
root = results / 'metrics'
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
    rounds=budget//(k2 if algorithm=="hierfavg" else 1)
    if launch and algorithm=="fedavg" and fail_round:
        st.error("FedAvg has no edges. Set the crash round to 0 or choose HierFAVG."); launch=False
    elif launch and fail_round>rounds:
        st.error(f"This run has only {rounds} cloud rounds (budget {budget} / {k2} edge steps). Choose a crash round from 1 to {rounds}, or 0 for no crash."); launch=False
    if launch:
        k2=k2 if algorithm=="hierfavg" else 1
        name=f"live_{algorithm}_{distribution}_{uuid.uuid4().hex[:8]}"
        output=root / (name+".csv")
        cmd=[sys.executable,"-u","-m","src.distributed.runner","--algorithm",algorithm,"--distribution",distribution,"--rounds",str(rounds),"--edge-steps",str(k2),"--slow-ms",str(slow),"--seed",str(seed),"--output",str(output)]
        if fail_round: cmd+=["--fail-edge","2","--fail-round",str(fail_round)]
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
            progress.progress(1.0); st.success(f"Completed: {name}. It is now selected under Individual runs."); st.session_state.runs=[f"metrics/{name}"]
        else: st.error(f"Experiment failed (exit code {code}). See output above.")


@st.cache_data
def read_run(path, modified):
    return pd.read_csv(path)

runs = {}
for folder in ('final','metrics'):
    for p in sorted((results/folder).glob('*.csv')):
        if p.name == 'summary.csv': continue
        try: df = read_run(str(p), p.stat().st_mtime_ns).sort_values('step', ignore_index=True)
        except (ValueError, KeyError): st.sidebar.warning(f'Skipped unreadable file: {folder}/{p.name}'); continue
        df['Cloud round'] = range(len(df))
        df['Accuracy (%)'] = df.accuracy*100
        for key in ('cloud_bytes','client_edge_bytes','total_bytes'): df[key.replace('_bytes',' (MB)')] = df[key]/1e6
        if 'round_seconds' in df: df['training_seconds'] = df.round_seconds.cumsum()
        runs[f'{folder}/{p.stem}'] = df
if not runs:
    st.warning('No experiment CSV files found.'); st.stop()

aggregate_tab, runs_tab = st.tabs(['Aggregated results (mean over seeds)', 'Individual runs'])

with aggregate_tab:
    # Final runs are named <configuration>_<distribution>_s<seed>.
    parts = []
    for name, df in runs.items():
        match = re.fullmatch(r'final/(.+)_(iid|non-iid)_s(\d+)', name)
        if match and 'training_seconds' in df: parts.append(df.assign(configuration=match[1], split=match[2], run_seed=int(match[3])))
    if not parts:
        st.info('No final experiments in results/final. Run experiments.py to create them.')
    else:
        data = pd.concat(parts, ignore_index=True)
        split = st.radio('Data distribution', sorted(data.split.unique()), horizontal=True)
        data = data[data.split==split]
        st.caption(f'{data.groupby(["configuration","run_seed"]).ngroups} runs from results/final. Each row and line is a mean over seeds; ± and error bars show one standard deviation.')
        per_run = data.groupby(['configuration','run_seed'], sort=False).agg(**{'Accuracy (%)':('Accuracy (%)','last'),'Cloud traffic (MB)':('cloud (MB)','last'),'Total traffic (MB)':('total (MB)','last'),'Training time (s)':('training_seconds','last'),'Detection (s)':('detection_seconds','sum'),'Recovery (s)':('recovery_seconds','sum'),'Surviving edges':('live_edges','last')})
        groups = per_run.groupby('configuration', sort=False)
        mean, std = groups.mean(), groups.std()
        table = pd.DataFrame({c: [f'{m:.2f} ± {d:.2f}' for m, d in zip(mean[c], std[c])] for c in mean.columns[:-1]}, index=mean.index)
        table.loc[mean['Detection (s)']==0, ['Detection (s)','Recovery (s)']] = 'no failure'
        table['Surviving edges'] = [str(int(v)) if v else 'no edges used' for v in mean['Surviving edges']]
        table.insert(0, 'Seeds', groups.size())
        st.dataframe(table, width="stretch")
        chosen = st.multiselect('Configurations in the charts', list(mean.index), default=[c for c in mean.index if c in ('fedavg','fedavg_e2','hierfavg','hierfavg_crash')])
        if chosen:
            curve = data[data.configuration.isin(chosen)].groupby(['configuration','step'], sort=False).agg(**{'Mean accuracy (%)':('Accuracy (%)','mean'),'std':('Accuracy (%)','std'),'Cloud traffic (MB)':('cloud (MB)','mean'),'Training time (s)':('training_seconds','mean')}).reset_index()
            a,b = st.columns(2)
            a.plotly_chart(px.line(curve,x='Cloud traffic (MB)',y='Mean accuracy (%)',error_y='std',color='configuration',markers=True),width="stretch")
            b.plotly_chart(px.line(curve,x='Training time (s)',y='Mean accuracy (%)',error_y='std',color='configuration',markers=True),width="stretch")
        st.caption('Traffic counts successful RPCs only. The computer slowed down during the experiments, so small time differences between configurations are not reliable.')

with runs_tab:
    if 'runs' not in st.session_state: st.session_state.runs = ['final/hierfavg_iid_s42','final/hierfavg_crash_iid_s42']
    st.session_state.runs = [n for n in st.session_state.runs if n in runs]
    selected = st.multiselect('Runs (one seed each)', list(runs), key='runs')
    st.caption('final/ holds the 36 report experiments, tested on 10,000 images. metrics/ holds demos and runs launched here, which use 1,000 test images by default, so their accuracy is not directly comparable.')
    if not selected:
        st.info('Select at least one run.'); st.stop()
    df = pd.concat([runs[n].assign(experiment=n) for n in selected], ignore_index=True)
    final = df.groupby('experiment',as_index=False).tail(1)
    timings = [c for c in ('training_seconds','elapsed_seconds') if c in df]
    a,b,c = st.columns(3)
    a.metric('Selected runs',len(selected)); b.metric('Highest final accuracy',f'{final.accuracy.max():.1%}'); c.metric('Largest training budget',int(df.step.max()))
    st.subheader('Learning convergence')
    a,b = st.columns(2)
    a.plotly_chart(px.line(df,x='step',y='Accuracy (%)',color='experiment',markers=True),width="stretch")
    b.plotly_chart(px.line(df,x='step',y='loss',color='experiment',markers=True),width="stretch")
    st.subheader('Edge failure and recovery')
    hier = df[(df.algorithm=='hierfavg') & df.live_edges.notna()] if 'live_edges' in df else df.iloc[:0]
    if hier.empty:
        st.info('None of the selected runs uses edges, or they were recorded before edge tracking was added.')
    else:
        failures = hier[hier.detection_seconds>0]
        a,b = st.columns(2)
        a.plotly_chart(px.line(hier,x='Cloud round',y='live_edges',color='experiment',line_shape='hv',markers=True,labels={'live_edges':'Surviving edges'}),width="stretch")
        if failures.empty: b.info('No edge failed in the selected runs.')
        else:
            b.plotly_chart(px.bar(failures,x='experiment',y=['detection_seconds','recovery_seconds'],barmode='group',labels={'value':'Seconds','variable':'Metric'}),width="stretch")
            st.dataframe(failures[['experiment','Cloud round','detection_seconds','recovery_seconds','round_seconds','live_edges']].rename(columns={'Cloud round':'Failed in cloud round','detection_seconds':'Detection (s)','recovery_seconds':'Recovery (s)','round_seconds':'Whole round (s)','live_edges':'Surviving edges'}),hide_index=True,width="stretch")
            st.caption('Detection is measured from sending the request, so it includes normal work done before the fault. Recovery is the time spent redoing the lost work.')
    st.subheader('Communication and execution')
    a,b = st.columns(2)
    a.plotly_chart(px.bar(final,x='experiment',y=['cloud (MB)','client_edge (MB)'],labels={'value':'Successful RPC traffic (MB)','variable':'Link'}),width="stretch")
    b.plotly_chart(px.bar(final,x='experiment',y=timings,barmode='group',labels={'value':'Seconds','variable':'Metric'}),width="stretch")
    st.caption('Network CSVs measure the application frames of successful RPCs; training_seconds excludes evaluation, elapsed_seconds includes it; local algorithm CSVs estimate model payloads. Timings exclude process startup. Compare matched training budgets and measurement methods.')
    st.dataframe(final,hide_index=True,width="stretch")
    st.download_button('Download selected runs',df.to_csv(index=False),'selected_runs.csv','text/csv')
