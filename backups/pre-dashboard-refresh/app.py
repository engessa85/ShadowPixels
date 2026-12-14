from pathlib import Path
import io, json, time, zipfile
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from core.steganography import load_rgb, max_bytes, capacity_bits, embed, extract, png_bytes
from core.image_quality import measure
from core.performance import run
from core.cnn_detection import load_model, predict
from core.dataset_preparation import prepare_cover, generate_pair
from core.evidence_manager import new_experiment

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / 'evidence'
DATA = EVIDENCE / 'dataset_100'
CNN = EVIDENCE / 'cnn'
PAGES = ['Overview', 'Hide Message (TX)', 'Extract Message (RX)', 'Image Quality', 'CNN Detection', 'Capacity Testing', 'Dataset & CNN Results', 'Complete System Demo', 'Evidence Archive']
ICONS = ['◈','↗','↙','◫','◎','▥','▦','▷','▤']
PALETTES = {'Light':('#f3f6fa','#ffffff','#e4eaf1','#142335','#52647b','#087f75'), 'Dark':('#0f172a','#182437','#26374b','#f1f5f9','#a5b4c8','#2dd4bf'), 'Night':('#050505','#121212','#252525','#eeeeee','#a3a3a3','#5eead4')}
st.set_page_config(page_title='ShadowPixels', page_icon='◈', layout='wide')
# Remember appearance in a local settings file, not in experimental evidence.
settings = ROOT / 'appearance.json'
try: default = json.loads(settings.read_text()).get('theme','Dark')
except (OSError, ValueError): default = 'Dark'
if default not in PALETTES: default = 'Dark'
with st.sidebar:
    st.markdown('## ◈ ShadowPixels\nImage security lab')
    theme = st.selectbox('Appearance', list(PALETTES), index=list(PALETTES).index(default))
    page = st.radio('Workspace', PAGES, format_func=lambda p: ICONS[PAGES.index(p)]+'  '+p, label_visibility='collapsed')
    st.caption('LOCAL WORKSPACE · GP2')
try:
    if theme != default: settings.write_text(json.dumps({'theme':theme}))
except OSError: pass
bg,panel,border,fg,muted,accent=PALETTES[theme]
st.markdown(f'''<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{background:{bg};color:{fg};}}
[data-testid="stSidebar"] {{background:{panel};border-right:1px solid {border};}}
.stApp p,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp [data-testid="stMarkdownContainer"] {{color:{fg};}}
[data-testid="stMetric"] {{background:{panel};border:1px solid {border};border-radius:16px;padding:18px;}}
[data-testid="stMetricValue"] {{color:{accent};}}
[data-testid="stFileUploaderDropzone"], [data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input, [data-baseweb="select"] > div, [data-testid="stNumberInput"] input {{background:{panel};color:{fg};border-color:{border};}}
.stButton button,.stDownloadButton button {{background:{panel};color:{fg};border:1px solid {border};border-radius:10px;}}
.stButton button:hover,.stDownloadButton button:hover {{border-color:{accent};color:{accent};}}
[data-testid="stSidebar"] [role="radiogroup"] label {{padding:8px;border-radius:8px;}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:{border};}}
.block-container {{padding-top:2.5rem;max-width:1300px;}}
</style>''', unsafe_allow_html=True)

def heading(title, subtitle):
    st.caption('SHADOWPIXELS  /  '+page.upper())
    st.title(title); st.caption(subtitle); st.divider()

def image_input(label,key,kind='cover'):
    choices=sorted((DATA/'test'/kind).glob('*.png'))
    source=st.radio('Image source', ['Upload image','Original test dataset'], horizontal=True,key=key+'source')
    if source=='Upload image':
        f=st.file_uploader(label,type=['png','bmp'],key=key)
        return load_rgb(io.BytesIO(f.getvalue())) if f else None
    if not choices: return None
    name=st.selectbox(label,choices,format_func=lambda p:p.name,key=key+'sample')
    return load_rgb(name)

def pair(c,s):
    a,b=st.columns(2); a.image(c,caption='Cover image'); b.image(s,caption='Stego image')

def metrics(q):
    a,b,c,d=st.columns(4); a.metric('PSNR',f"{q['psnr_db']:.2f} dB"); b.metric('SSIM',f"{q['ssim']:.8f}" if q['ssim'] is not None else 'N/A'); c.metric('MSE',f"{q['mse']:.8f}"); d.metric('Changed pixels',q['changed_pixels'])
    st.json(q)

def save(kind, meta, files):
    folder=new_experiment(ROOT/'experiments',kind,meta)
    for name,data in files.items(): (folder/name).write_bytes(data)
    st.success('Evidence saved: '+folder.name)

def csv_bytes(rows): return pd.DataFrame(rows).to_csv(index=False).encode()

def download(name,data): st.download_button('Download '+name,data,file_name=name,key='dl_'+name)

def graph(df,x,y):
    fig=px.line(df,x=x,y=y,markers=True,template='plotly_white' if theme=='Light' else 'plotly_dark',color_discrete_sequence=[accent]); fig.update_layout(paper_bgcolor=bg,plot_bgcolor=panel,font_color=fg); st.plotly_chart(fig,use_container_width=True)

@st.cache_resource
def model(): return load_model()

def prediction(p):
    result=predict(model(),p); st.metric('CNN prediction',result['label']); st.progress(result['stego_score'],text=f"Stego score: {result['stego_score']:.2%}"); st.caption('Pilot model score, not proof of hidden data.'); return result

def tx_result(c,message):
    start=time.perf_counter(); s=embed(c,message); tx=time.perf_counter()-start
    s=load_rgb(io.BytesIO(png_bytes(s))); start=time.perf_counter(); recovered=extract(s); rx=time.perf_counter()-start
    q=measure(c,s); return s,q,dict(tx_seconds=tx,rx_seconds=rx,bytes_match=recovered==message.encode(),crc32_pass=True)

try:
    if page=='Overview':
        heading('System overview','Adaptive image steganography and CNN-based detection')
        m=json.loads((CNN/'test_metrics.json').read_text()); a,b,c=st.columns(3); a.metric('Pilot CNN test accuracy',f"{m['accuracy']:.0%}"); b.metric('Original dataset','200 images'); c.metric('Peppers tested maximum','32,234 B')
        st.subheader('Original experiment · payload and quality'); df=pd.read_csv(EVIDENCE/'simple_results_peppers/results.csv'); st.dataframe(df,use_container_width=True); graph(df,'text_bytes' if 'text_bytes' in df else df.columns[0], 'psnr_db')
        st.caption('Historical measurements, not live results. Select a module in the sidebar to start an experiment.')
    elif page=='Hide Message (TX)':
        heading('Hide a message','Create a lossless stego image using the original adaptive LSB engine.')
        c=image_input('Cover image','tx'); msg=st.text_area('Secret message');
        if c is not None:
            st.metric('Maximum text capacity',f'{max_bytes(c):,} bytes'); st.caption(f'Message: {len(msg.encode()):,} UTF-8 bytes'); st.progress(min(1,len(msg.encode())/max(1,max_bytes(c))))
            if st.button('Embed message',type='primary'):
                if len(msg.encode())*8+96>int(capacity_bits(c)*.8): raise ValueError('Normal TX is limited to 80% of available slots, including header. Use Capacity Testing for stress tests.')
                s,q,t=tx_result(c,msg); st.session_state['tx_result']=(c,s,q,t); save('tx',{'message_bytes':len(msg.encode())},{'cover.png':png_bytes(c),'stego.png':png_bytes(s),'metrics.csv':csv_bytes([{**q,**t}])})
        if 'tx_result' in st.session_state:
            c,s,q,t=st.session_state.tx_result; pair(c,s); metrics(q); download('stego.png',png_bytes(s)); st.caption('Last completed TX experiment')
    elif page=='Extract Message (RX)':
        heading('Recover a message','Read SHPX header, payload and CRC32 from a stego image.')
        use=st.checkbox('Use last TX image',disabled='tx_result' not in st.session_state)
        p=st.session_state.tx_result[1] if use else image_input('Stego image','rx','stego')
        if p is not None and st.button('Extract message',type='primary'):
            msg=extract(p).decode('utf-8'); st.session_state['rx_message']=msg; save('rx',{'bytes':len(msg.encode()),'crc32_pass':True},{'stego.png':png_bytes(p)})
        if 'rx_message' in st.session_state: st.success('Last successful extraction · SHPX and CRC32 passed'); st.code(st.session_state.rx_message,language=None); download('recovered.txt',st.session_state.rx_message.encode())
    elif page=='Image Quality':
        heading('Image quality analysis','Compare matching RGB images and inspect their differences.')
        use=st.checkbox('Use last TX pair',disabled='tx_result' not in st.session_state)
        if use: c,s=st.session_state.tx_result[:2]
        else:
            a,b=st.columns(2)
            with a: c=image_input('Cover','qc')
            with b: s=image_input('Stego','qs','stego')
        if c is not None and s is not None:
            q=measure(c,s); pair(c,s); metrics(q); diff=np.clip(np.abs(c.astype(int)-s.astype(int))*64,0,255).astype('uint8'); st.image(diff,caption='Amplified absolute difference ×64',width=300)
            if st.button('Save quality evidence'): save('quality',{}, {'cover.png':png_bytes(c),'stego.png':png_bytes(s),'difference.png':png_bytes(diff),'metrics.csv':csv_bytes([q])})
    elif page=='CNN Detection':
        heading('CNN steganalysis','Inference with the saved residual CNN + batch normalization. No retraining.')
        use=st.checkbox('Use last TX image',disabled='tx_result' not in st.session_state); p=st.session_state.tx_result[1] if use else image_input('Input image','cnn','stego')
        if p is not None:
            st.image(p,width=256); st.caption('Requires 256 × 256 RGB; no resizing after embedding.')
            if st.button('Analyze image',type='primary'):
                result=prediction(p); save('cnn',{'model':'residual_bn090_best.keras'},{'input.png':png_bytes(p),'prediction.csv':csv_bytes([result])})
    elif page=='Capacity Testing':
        heading('Capacity and performance','Run actual TX/RX experiments and compare PSNR, SSIM and MSE.')
        c=image_input('Cover image','cap'); custom=st.text_input('Custom sizes in bytes (optional, comma separated)','')
        if c is not None:
            st.metric('Maximum payload',max_bytes(c))
            if st.button('Run capacity experiments',type='primary'):
                sizes=[int(x.strip()) for x in custom.split(',')] if custom.strip() else None
                with st.spinner('Running experiments…'): df=pd.DataFrame(list(run(c,sizes)))
                st.session_state['cap_results']=df; save('capacity',{'sizes':df.text_bytes.tolist()},{'cover.png':png_bytes(c),'results.csv':df.to_csv(index=False).encode()})
        if 'cap_results' in st.session_state:
            df=st.session_state.cap_results; st.dataframe(df,use_container_width=True)
            for y in ['psnr_db','ssim','mse','tx_seconds','rx_seconds']: graph(df,'text_bytes',y)
            download('capacity_results.csv',df.to_csv(index=False).encode())
    elif page=='Dataset & CNN Results':
        heading('Dataset and model evaluation','Original pilot evidence and optional new pair generation.')
        a,b,c=st.columns(3); a.metric('Training',140); b.metric('Validation',30); c.metric('Testing',30)
        st.image(str(CNN/'training_curves.png')); st.image(str(CNN/'test_confusion_matrix.png'),width=500); st.json(json.loads((CNN/'test_metrics.json').read_text())); st.dataframe(pd.read_csv(CNN/'test_predictions.csv'))
        st.subheader('Generate new dataset pairs'); files=st.file_uploader('Cover images',type=['png','bmp','jpg','jpeg'],accept_multiple_files=True,key='dataset'); fraction=st.slider('Slot usage',.1,.8,.5)
        if files and st.button('Generate pairs'):
            buf=io.BytesIO(); rows=[]
            with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
                for i,f in enumerate(files):
                    c=prepare_cover(io.BytesIO(f.getvalue())); name=f'{i:04d}_{Path(f.name).stem}.png'; s,msg=generate_pair(c,name,fraction); z.writestr('cover/'+name,png_bytes(c)); z.writestr('stego/'+name,png_bytes(s)); rows.append({'name':name,'bytes':len(msg),'verified':extract(s)==msg,**measure(c,s)})
                z.writestr('embedding_report.csv',csv_bytes(rows))
            st.session_state['dataset_zip']=buf.getvalue(); save('dataset',{'fraction':fraction},{'pairs.zip':buf.getvalue(),'embedding_report.csv':csv_bytes(rows)})
        if 'dataset_zip' in st.session_state: download('generated_pairs.zip',st.session_state.dataset_zip)
    elif page=='Complete System Demo':
        heading('Complete system demo','Embed, recover, measure and classify using a single cover image.')
        c=image_input('Cover image','demo'); msg=st.text_area('Demonstration message','ShadowPixels GP2'); resize=st.checkbox('Prepare 256 × 256 cover before embedding',value=True)
        if c is not None and st.button('Run complete demo',type='primary'):
            if resize: c=prepare_cover(io.BytesIO(png_bytes(c)))
            if len(msg.encode())*8+96>int(capacity_bits(c)*.8): raise ValueError('Normal operation limited to 80% of slots.')
            s,q,t=tx_result(c,msg); pair(c,s); metrics(q); st.success('Recovered: '+extract(s).decode()); result={}
            try: result=prediction(s)
            except Exception as e: st.warning('CNN unavailable: '+str(e))
            save('demo',{'message_bytes':len(msg.encode()),'cnn_completed':bool(result)},{'cover.png':png_bytes(c),'stego.png':png_bytes(s),'metrics.csv':csv_bytes([{**q,**t,**result}])}); st.session_state['demo_png']=png_bytes(s)
        if 'demo_png' in st.session_state: download('demo_stego.png',st.session_state.demo_png)
    elif page=='Evidence Archive':
        heading('Results and evidence archive','Original records are read-only in the interface; new experiments are saved separately.')
        source=st.radio('Collection',['Original evidence','New experiments'],horizontal=True); root=EVIDENCE if source=='Original evidence' else ROOT/'experiments'; files=sorted(p for p in root.rglob('*') if p.is_file()); st.metric('Files',len(files))
        if files:
            f=st.selectbox('Evidence file',files,format_func=lambda p:str(p.relative_to(root)))
            if f.suffix=='.csv': st.dataframe(pd.read_csv(f),use_container_width=True)
            elif f.suffix=='.png': st.image(str(f))
            elif f.suffix=='.json': st.json(json.loads(f.read_text()))
            download(f.name,f.read_bytes())
            if st.button('Prepare collection ZIP'):
                buf=io.BytesIO()
                with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
                    for f in files: z.write(f,f.relative_to(root))
                st.session_state['archive_zip']=buf.getvalue(); st.session_state['archive_source']=source
            if st.session_state.get('archive_source')==source: download('evidence.zip',st.session_state.archive_zip)
except Exception as error:
    st.error(str(error))
