from pathlib import Path
import io, json, time, zipfile
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from core.steganography import load_rgb, max_bytes, capacity_bits, embed, extract, png_bytes
from core.image_quality import measure
from core.performance import run
from core.cnn_detection import MODEL, load_model, predict
from core.dataset_preparation import prepare_cover
from core.evidence_manager import new_experiment
from dashboard_ui import dashboard, heading, style_chart

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / 'evidence'
DATA = EVIDENCE / 'dataset_100'
CNN = EVIDENCE / 'cnn'
PSNR_TARGET_DB = 40
st.set_page_config(page_title='ShadowPixels | Image Steganography and Analysis', page_icon=':material/shield_lock:', layout='wide')
page, theme = dashboard()

def image_input(label, key, kind='cover', on_upload_change=None):
    source=st.radio('Image source', ['Upload image','Original test dataset'], horizontal=True,key=key+'source')
    if source=='Upload image':
        f=st.file_uploader(label,type=['png','bmp'],key=key,on_change=on_upload_change)
        return load_rgb(io.BytesIO(f.getvalue())) if f else None
    choices = sorted((DATA/'test'/kind).glob('*.png') if kind else (DATA/'test').glob('*/*.png'))
    if not choices: return None
    name=st.selectbox(label,choices,format_func=lambda p:p.name if kind else f'{p.parent.name.title()} / {p.name}',key=key+'sample')
    return load_rgb(name)

def pair(c,s):
    a,b=st.columns(2); a.image(c,caption='Cover image', alt='Original image before embedding'); b.image(s,caption='Stego image', alt='Image containing the embedded payload')

def metrics(q):
    a,b,c,d=st.columns(4); a.metric('PSNR',f"{q['psnr_db']:.2f} dB", border=True); b.metric('SSIM',f"{q['ssim']:.8f}" if q['ssim'] is not None else 'N/A', border=True); c.metric('MSE',f"{q['mse']:.8f}", border=True); d.metric('Changed pixels',q['changed_pixels'], border=True)


def show_quality(q, image):
    metrics(q)
    height, width = image.shape[:2]
    checks = [
        ('Red channel unchanged', 'Passed' if q['red_unchanged'] else 'Failed'),
        ('Green channel unchanged', 'Passed' if q['green_unchanged'] else 'Failed'),
        ('Blue bits 8 to 3 unchanged', 'Passed' if q['blue_upper_bits_unchanged'] else 'Failed'),
        ('Maximum blue-value change', str(q['max_blue_change'])),
        ('Changed-pixel count', f"{q['changed_pixels']:,}"),
        ('Changed-pixel percentage', f"{q['changed_pixels'] / (width * height):.2%}"),
        (f'PSNR target (≥ {PSNR_TARGET_DB} dB)', 'Passed' if q['psnr_db'] >= PSNR_TARGET_DB else 'Failed'),
    ]
    st.subheader('Engineering verification')
    st.table(pd.DataFrame(checks, columns=['Check', 'Result']), hide_index=True,
             alt='Channel integrity, changed pixels and PSNR target verification')


def json_bytes(record):
    # Preserve infinite PSNR for identical images in valid JSON.
    record = {key: str(value) if isinstance(value, float) and not np.isfinite(value) else value
              for key, value in record.items()}
    return json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')

def save(kind, meta, files, *, announce=True):
    folder=new_experiment(ROOT/'experiments',kind,meta)
    for name,data in files.items(): (folder/name).write_bytes(data)
    if announce:
        st.success('Evidence saved: '+folder.name)
    return folder.name

def csv_bytes(rows): return pd.DataFrame(rows).to_csv(index=False).encode()

def download(name,data): st.download_button('Download '+name,data,file_name=name,key='dl_'+name)

def graph(df,x,y):
    template = 'plotly_white' if theme == 'Light' else 'plotly_dark'
    fig = px.line(df, x=x, y=y, markers=True, template=template)
    style_chart(fig, theme)
    st.plotly_chart(fig, theme=None, width='stretch', alt=f'{y} by embedded payload size')


@st.cache_resource
def model(): return load_model()

def timed_prediction(cnn, pixels):
    started = time.perf_counter()
    result = predict(cnn, pixels)
    return {**result, 'processing_seconds': time.perf_counter() - started}


def dimensions(image):
    height, width = image.shape[:2]
    return f'{width} × {height} RGB'


def reset_cover_confirmation():
    st.session_state.pop('demo_cover_confirmed', None)


def show_prediction(result):
    label = result['label']
    st.badge(f'Predicted class · {label}', color='green' if label == 'Cover' else 'yellow')
    st.progress(result['cover_score'], text=f":green[Cover score · {result['cover_score']:.2%}]")
    st.progress(result['stego_score'], text=f":orange[Stego score · {result['stego_score']:.2%}]")


def show_demo_image(title, image, expected, result):
    with st.container(border=True):
        st.subheader(title)
        st.image(image, width=256, alt=f'{title} used for CNN scoring')
        st.caption(dimensions(image))
        st.write(f'Expected class · {expected or "Unknown"}')
        if 'error' in result:
            st.warning('CNN unavailable: ' + result['error'])
        else:
            show_prediction(result)
            if expected is not None:
                correct = result['label'] == expected
                st.badge('Correct prediction' if correct else 'Incorrect prediction',
                         color='green' if correct else 'red')


def demo_predictions(cover, stego, expected_cover):
    inputs = [('cover', cover, expected_cover), ('stego', stego, 'Stego')]
    rows = []
    try:
        cnn = model()
    except Exception as error:
        return [{'image': role, 'expected_class': expected, 'dimensions': dimensions(image), 'error': str(error)}
                for role, image, expected in inputs]
    for role, image, expected in inputs:
        row = {'image': role, 'expected_class': expected, 'dimensions': dimensions(image)}
        try:
            row.update(timed_prediction(cnn, image))
        except Exception as error:
            row['error'] = str(error)
        else:
            row['correct'] = None if expected is None else row['label'] == expected
        rows.append(row)
    return rows

def tx_result(c,message):
    start=time.perf_counter(); s=embed(c,message); tx=time.perf_counter()-start
    s=load_rgb(io.BytesIO(png_bytes(s))); start=time.perf_counter(); recovered=extract(s); rx=time.perf_counter()-start
    q=measure(c,s); return s,q,dict(tx_seconds=tx,rx_seconds=rx,bytes_match=recovered==message.encode(),crc32_pass=True)

try:
    if page=='Overview':
        heading('System overview','Adaptive image steganography and CNN-based detection')
        m=json.loads((CNN/'test_metrics.json').read_text()); a,b,c=st.columns(3); a.metric('Pilot CNN test accuracy',f"{m['accuracy']:.0%}", border=True); b.metric('Original dataset','200 images', border=True); c.metric('Peppers tested maximum','32,234 B', border=True)
        st.subheader('Original experiment · payload and quality'); df=pd.read_csv(EVIDENCE/'simple_results_peppers/results.csv'); st.dataframe(df, width='stretch', alt='Payload sizes and measured image quality'); graph(df,'text_bytes' if 'text_bytes' in df else df.columns[0], 'psnr_db')
        st.caption('Historical measurements, not live results. Select a module in the sidebar to start an experiment.')
    elif page=='Hide Message (TX)':
        heading('Hide a message','Create a lossless stego image using the original adaptive LSB engine.')
        c=image_input('Cover image','tx'); msg=st.text_area('Secret message');
        if c is not None:
            st.metric('Maximum text capacity',f'{max_bytes(c):,} bytes', border=True); st.caption(f'Message: {len(msg.encode()):,} UTF-8 bytes'); st.progress(min(1,len(msg.encode())/max(1,max_bytes(c))))
            if st.button('Embed message',type='primary'):
                if len(msg.encode())*8+96>int(capacity_bits(c)*.8): raise ValueError('Normal TX is limited to 80% of available slots, including header. Use Capacity Testing for stress tests.')
                s,q,t=tx_result(c,msg); st.session_state['tx_result']=(c,s,q,t); save('tx',{'message_bytes':len(msg.encode())},{'cover.png':png_bytes(c),'stego.png':png_bytes(s),'metrics.csv':csv_bytes([{**q,**t}])})
        if 'tx_result' in st.session_state:
            c,s,q,t=st.session_state.tx_result; pair(c,s); metrics(q); st.json(q); download('stego.png',png_bytes(s)); st.caption('Last completed TX experiment')
    elif page=='Extract Message (RX)':
        heading('Recover a message','Read SHPX header, payload and CRC32 from a stego image.')
        use=st.checkbox('Use last TX image',disabled='tx_result' not in st.session_state)
        p=st.session_state.tx_result[1] if use else image_input('Stego image','rx','stego')
        if p is not None and st.button('Extract message',type='primary'):
            msg=extract(p).decode('utf-8'); st.session_state['rx_message']=msg; save('rx',{'bytes':len(msg.encode()),'crc32_pass':True},{'stego.png':png_bytes(p)})
        if 'rx_message' in st.session_state: st.success('Last successful extraction · SHPX and CRC32 passed'); st.code(st.session_state.rx_message,language=None); download('recovered.txt',st.session_state.rx_message.encode())
    elif page=='Image Quality':
        heading('Image quality analysis','Compare matching RGB images and inspect their differences.')
        a,b=st.columns(2)
        with a: c=image_input('Cover','qc')
        with b: s=image_input('Stego','qs','stego')
        if c is not None and s is not None:
            q = measure(c, s)
            pair(c, s)
            show_quality(q, c)
            if st.button('Save quality evidence'):
                diff = np.clip(np.abs(c.astype(int) - s.astype(int)) * 64, 0, 255).astype('uint8')
                save('quality', {'psnr_target_db': PSNR_TARGET_DB}, {
                    'cover.png': png_bytes(c), 'stego.png': png_bytes(s),
                    'difference.png': png_bytes(diff), 'metrics.csv': csv_bytes([q]),
                    'metrics.json': json_bytes(q),
                })
    elif page=='CNN Detection':
        heading('CNN steganalysis','Inference with the saved residual CNN + batch normalization. No retraining.')
        use=st.checkbox('Use last TX image',disabled='tx_result' not in st.session_state); p=st.session_state.tx_result[1] if use else image_input('Input image','cnn',kind=None)
        if p is not None:
            st.image(p, width=256, alt='Selected input for CNN classification'); st.caption('Requires 256 × 256 RGB; no resizing after embedding.')
            if st.button('Analyze image',type='primary'):
                st.session_state.pop('cnn_analysis', None)
                result = timed_prediction(model(), p)
                result.update(model=MODEL.name, dimensions=dimensions(p))
                try:
                    folder = save('cnn', {'model': MODEL.name}, {
                        'input.png': png_bytes(p), 'prediction.csv': csv_bytes([result]),
                    }, announce=False)
                    evidence_status = (True, 'Evidence saved: ' + folder)
                except OSError as error:
                    evidence_status = (False, 'Evidence saving failed: ' + str(error))
                st.session_state['cnn_analysis'] = (p, result, evidence_status)
            previous = st.session_state.get('cnn_analysis')
            if previous is not None and np.array_equal(p, previous[0]):
                _, result, (saved, evidence_message) = previous
                with st.container(border=True):
                    st.subheader('CNN result')
                    st.caption(f"{result['model']} · {result['dimensions']} · Inference {result['processing_seconds'] * 1000:,.1f} ms")
                    show_prediction(result)
                    st.caption('These model prediction scores express how the CNN classified the image.')
                    if saved:
                        st.success(evidence_message)
                    else:
                        st.error(evidence_message)
    elif page=='Capacity Testing':
        heading('Capacity and performance','Run actual TX/RX experiments and compare PSNR, SSIM and MSE.')
        c=image_input('Cover image','cap'); custom=st.text_input('Custom sizes in bytes (optional, comma separated)','')
        if c is not None:
            st.metric('Maximum payload',max_bytes(c), border=True)
            if st.button('Run capacity experiments',type='primary'):
                sizes=[int(x.strip()) for x in custom.split(',')] if custom.strip() else None
                with st.spinner('Running experiments…'): df=pd.DataFrame(list(run(c,sizes)))
                st.session_state['cap_results']=df; save('capacity',{'sizes':df.text_bytes.tolist()},{'cover.png':png_bytes(c),'results.csv':df.to_csv(index=False).encode()})
        if 'cap_results' in st.session_state:
            df=st.session_state.cap_results; st.dataframe(df, width='stretch', alt='Payload sizes and measured image quality')
            for y in ['psnr_db','ssim','mse','tx_seconds','rx_seconds']: graph(df,'text_bytes',y)
            download('capacity_results.csv',df.to_csv(index=False).encode())
    elif page=='Complete System Demo':
        heading('Complete system demo','Embed, recover, measure and compare the CNN scores before and after embedding.')
        original = image_input('Cover image', 'demo', on_upload_change=reset_cover_confirmation)
        from_dataset = st.session_state.demosource == 'Original test dataset'
        confirmed = False
        if original is not None and not from_dataset:
            confirmed = st.checkbox('I confirm that the uploaded image is a cover', key='demo_cover_confirmed')
        msg = st.text_area('Demonstration message', 'ShadowPixels GP2')
        resize = st.checkbox('Prepare a 256 × 256 cover when the input is a different size', value=True)

        if original is not None and st.button('Run complete demo', type='primary'):
            prepared = resize and original.shape != (256, 256, 3)
            cover = prepare_cover(io.BytesIO(png_bytes(original))) if prepared else original
            if len(msg.encode()) * 8 + 96 > int(capacity_bits(cover) * .8):
                raise ValueError('Normal operation limited to 80% of slots.')
            stego, quality, recovery = tx_result(cover, msg)
            recovered = extract(stego).decode('utf-8')
            expected = 'Cover' if from_dataset or confirmed else None
            before, after = demo_predictions(cover, stego, expected)
            difference = None
            if 'stego_score' in before and 'stego_score' in after:
                difference = (after['stego_score'] - before['stego_score']) * 100

            stego_png = png_bytes(stego)
            report = {**quality, **recovery, 'stego_score_change_pp': difference}
            files = {
                'cover.png': png_bytes(cover), 'stego.png': stego_png,
                'metrics.csv': csv_bytes([report]), 'metrics.json': json_bytes(report),
                'predictions.csv': csv_bytes([before, after]),
                'recovery.json': json_bytes(recovery),
                'recovered.txt': recovered.encode('utf-8'),
            }
            if prepared:
                files['original_input.png'] = png_bytes(original)
            provenance = 'Dataset cover' if from_dataset else 'Confirmed upload' if confirmed else 'Unverified upload'
            input_file = st.session_state.demosample if from_dataset else st.session_state.demo
            folder = save('demo', {
                'message_bytes': len(msg.encode()), 'model': MODEL.name,
                'input_source': provenance, 'input_name': input_file.name,
                'original_dimensions': dimensions(original),
                'cover_dimensions': dimensions(cover), 'prepared_before_embedding': prepared,
                'prepare_if_needed': resize, 'cnn_completed': difference is not None,
                'psnr_target_db': PSNR_TARGET_DB,
            }, files, announce=False)
            st.session_state['demo_comparison'] = {
                'cover': cover, 'stego': stego, 'quality': quality, 'recovered': recovered,
                'recovery': recovery, 'before': before, 'after': after,
                'difference': difference, 'prepared': prepared, 'folder': folder,
            }
            st.session_state['demo_png'] = stego_png

        if 'demo_comparison' in st.session_state:
            demo = st.session_state.demo_comparison
            cover_title = 'Prepared cover before embedding' if demo['prepared'] else 'Input before embedding'
            if demo['prepared']:
                st.caption('The input was prepared before embedding. The CNN scored the prepared cover and its matching stego image.')
            left, right = st.columns(2)
            with left:
                show_demo_image(cover_title, demo['cover'], demo['before']['expected_class'], demo['before'])
            with right:
                show_demo_image('Stego after embedding', demo['stego'], 'Stego', demo['after'])
            st.caption('These model prediction scores express how the CNN classified each image.')
            difference = demo['difference']
            if difference is not None:
                formatted = f'{difference:+.4g}' if difference != 0 else '0.00'
                st.metric('Stego score change (after minus before)', f'{formatted} pp', border=True)
            show_quality(demo['quality'], demo['cover'])
            st.success('CRC32 verification passed')
            if demo['recovery']['bytes_match']:
                st.success('Recovered: ' + demo['recovered'])
            else:
                st.error('Recovered bytes differ from the input message.')
            st.success('Evidence saved: ' + demo['folder'])
        if 'demo_png' in st.session_state: download('demo_stego.png',st.session_state.demo_png)
    elif page=='Evidence Archive':
        heading('Results and evidence archive','Original records are read-only in the interface; new experiments are saved separately.')
        source=st.radio('Collection',['Original evidence','New experiments'],horizontal=True); root=EVIDENCE if source=='Original evidence' else ROOT/'experiments'; files=sorted(p for p in root.rglob('*') if p.is_file()); st.metric('Files',len(files), border=True)
        if files:
            f=st.selectbox('Evidence file',files,format_func=lambda p:str(p.relative_to(root)))
            if f.suffix=='.csv': st.dataframe(pd.read_csv(f), width='stretch', alt=f'Archived data from {f.name}')
            elif f.suffix=='.png': st.image(str(f), alt=f'Archived image {f.stem}')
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
