"""Streamlit에 없는 두 가지: 화면 어디서나 Ctrl+V로 이미지 올리기, 한 번에 복사하는 버튼."""

import streamlit as st

# 붙여넣은 이미지를 업로더의 파일 입력에 넣어, 직접 고른 파일과 똑같이 처리되게 한다.
_PASTE_JS = """
export default function() {
  const onPaste = (event) => {
    const images = [...(event.clipboardData?.files || [])].filter((f) => f.type.startsWith('image/'));
    const input = document.querySelector('[data-testid="stFileUploader"] input[type="file"]');
    if (!images.length || !input) return;
    event.preventDefault();
    const box = new DataTransfer();
    images.forEach((f, i) => box.items.add(new File([f], `붙여넣기-${Date.now()}-${i}.png`, { type: f.type })));
    input.files = box.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  };
  document.addEventListener('paste', onPaste);
  return () => document.removeEventListener('paste', onPaste);
}
"""

_COPY_HTML = '<pre></pre><button type="button" aria-live="polite">단톡용 문구 복사</button>'
_COPY_CSS = """
pre { margin: 0 0 .75rem; padding: 1.25rem 1.35rem; white-space: pre-wrap; word-break: keep-all; line-height: 1.7;
  font: 1rem var(--st-font); color: var(--st-text-color); background: var(--st-secondary-background-color); border-radius: 20px; }
button { width: 100%; min-height: 56px; padding: .9rem; border: 0; transition: filter .15s ease; border-radius: 14px; cursor: pointer;
  font: 700 1.05rem var(--st-font); color: var(--st-background-color); background: var(--st-primary-color); }
button:hover { filter: brightness(.93); }
button:focus-visible { outline: 3px solid var(--st-text-color); outline-offset: 2px; }
"""
_COPY_JS = """
export default function({ data, parentElement }) {
  const text = parentElement.querySelector('pre');
  const button = parentElement.querySelector('button');
  const label = '단톡용 문구 복사';
  text.textContent = data;
  button.textContent = label;
  const legacyCopy = () => {
    const area = document.createElement('textarea');
    area.value = data;
    document.body.appendChild(area);
    area.select();
    const copied = document.execCommand('copy');
    area.remove();
    return copied;
  };
  button.onclick = async () => {
    let copied = false;
    try { await navigator.clipboard.writeText(data); copied = true; } catch { copied = legacyCopy(); }
    button.textContent = copied ? '복사했어요. 단톡방에 붙여 넣으세요' : '복사가 막혔어요. 위 문구를 직접 선택해 주세요';
    setTimeout(() => { button.textContent = label; }, 2500);
  };
}
"""

_paste = st.components.v2.component("paste_images", js=_PASTE_JS)
_copy = st.components.v2.component("copy_message", html=_COPY_HTML, css=_COPY_CSS, js=_COPY_JS)


def paste_listener() -> None:
    _paste(key="paste_images")


def copy_box(text: str) -> None:
    _copy(data=text, key="copy_message")
