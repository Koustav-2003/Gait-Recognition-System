from pathlib import Path

import numpy as np
import streamlit as st
from ultralytics import YOLO

from gait.gaitbase import load_model
from gait.video import video_embedding

st.set_page_config(page_title='Gait Recognition', page_icon='🚶', layout='centered')
st.title('Gait Recognition')
st.caption('An experimental GaitBase and YOLO26 walking-video demo.')
st.info('Register walking videos, then compare another video with the current session gallery. Use a clear side view with one person.')
st.warning('Only process people who consent. Scores are not probabilities, and this demo is not a reliable identity or security system.')


@st.cache_resource
def resources():
    path = Path(__file__).resolve().parent / 'checkpoints' / 'gaitbase_best.pt'
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    model, device, epoch = load_model(path)
    detector = YOLO('yolo26n-seg.pt')
    return model, device, epoch, detector


if 'gallery' not in st.session_state:
    st.session_state.gallery = {}

try:
    model, device, epoch, detector = resources()
except Exception as exc:
    st.error(f'Could not load the gait model or YOLO26: {exc}')
    st.stop()

st.caption(f'GaitBase checkpoint epoch {epoch} · 24 frames · {device}')
register, compare, gallery_tab = st.tabs(['Register', 'Compare', 'Gallery'])

with register:
    name = st.text_input('Person’s name or ID', max_chars=80)
    video = st.file_uploader('Walking video', type=['mp4', 'avi', 'mov'], key='register')
    consent = st.checkbox('I have consent to process this person’s video.', key='register_consent')
    if st.button('Register video', type='primary', use_container_width=True):
        if not name.strip() or video is None or not consent:
            st.error('Enter a name, select a video and confirm consent.')
        else:
            try:
                with st.spinner('Extracting silhouettes and computing gait features...'):
                    vector, count = video_embedding(video, model, device, detector)
                    st.session_state.gallery.setdefault(name.strip(), []).append(vector)
                st.success(f'Registered. {count} usable frames were detected.')
            except Exception as exc:
                st.error(str(exc))

with compare:
    query = st.file_uploader('Walking video to compare', type=['mp4', 'avi', 'mov'], key='compare')
    consent = st.checkbox('I have consent to process this video.', key='compare_consent')
    if st.button('Compare with gallery', type='primary', use_container_width=True):
        if query is None or not consent:
            st.error('Select a video and confirm consent.')
        elif not st.session_state.gallery:
            st.error('Register a person in this session first.')
        else:
            try:
                with st.spinner('Extracting silhouettes and comparing gait features...'):
                    vector, count = video_embedding(query, model, device, detector)
                    results = sorted(
                        [(name, max(float(np.dot(vector, sample)) for sample in samples))
                         for name, samples in st.session_state.gallery.items()],
                        key=lambda item: item[1], reverse=True,
                    )
                st.subheader(f'Closest gallery entry: {results[0][0]}')
                st.caption(f'Cosine similarity: {results[0][1]:.3f} · {count} usable frames')
                st.warning('A closest entry is always returned, even if it is a different person. No unknown-person threshold is calibrated for real videos.')
                st.dataframe([{'Entry': name, 'Similarity': round(score, 3)} for name, score in results], hide_index=True, use_container_width=True)
            except Exception as exc:
                st.error(str(exc))

with gallery_tab:
    if not st.session_state.gallery:
        st.write('No videos registered in this session.')
    else:
        for name, samples in st.session_state.gallery.items():
            st.write(f'{name}: {len(samples)} sample(s)')
        name = st.selectbox('Person to remove', sorted(st.session_state.gallery))
        if st.button('Remove person'):
            del st.session_state.gallery[name]
            st.rerun()
        if st.button('Clear all entries'):
            st.session_state.gallery = {}
            st.rerun()
    st.caption('Gallery entries exist only in this browser session. Uploaded videos are saved temporarily for processing and removed afterwards; abrupt crashes may leave temporary files behind.')
