!pip install gradio transformers torch sentencepiece gtts

from transformers import pipeline
from gtts import gTTS
import gradio as gr
import os
import uuid

models = {
    ("English", "French"): "Helsinki-NLP/opus-mt-en-fr",
    ("French", "English"): "Helsinki-NLP/opus-mt-fr-en",
    ("English", "German"): "Helsinki-NLP/opus-mt-en-de",
    ("German", "English"): "Helsinki-NLP/opus-mt-de-en",
    ("English", "Spanish"): "Helsinki-NLP/opus-mt-en-es",
    ("Spanish", "English"): "Helsinki-NLP/opus-mt-es-en",
    ("English", "Urdu"): "Helsinki-NLP/opus-mt-en-ur",
    ("Urdu", "English"): "Helsinki-NLP/opus-mt-ur-en"
}

loaded_pipelines = {}

def get_pipeline(source, target):
    key = (source, target)

    if key not in models:
        return None

    if key not in loaded_pipelines:
        loaded_pipelines[key] = pipeline(
            "translation",
            model=models[key]
        )

    return loaded_pipelines[key]

def translate_text(text, source, target):
    translator = get_pipeline(source, target)

    if translator is None:
        return "Language pair not supported.", None

    result = translator(text)

    translated = result[0]["translation_text"]

    audio_path = f"{uuid.uuid4()}.mp3"

    speech = gTTS(translated)
    speech.save(audio_path)

    return translated, audio_path

source_languages = ["English", "French", "German", "Spanish", "Urdu"]
target_languages = ["English", "French", "German", "Spanish", "Urdu"]

with gr.Blocks(theme=gr.themes.Soft()) as app:

    gr.Markdown(
        """
        # AI Language Translation Tool
        
        Translate text instantly using Hugging Face NLP models.
        """
    )
    with gr.Row():
        source = gr.Dropdown(
            choices=source_languages,
            label="Source Language",
            value="English"
        )
        target = gr.Dropdown(
            choices=target_languages,
            label="Target Language",
            value="French"
        )
    text_input = gr.Textbox(
        label="Enter Text",
        lines=8,
        placeholder="Type text here..."
    )
    translate_btn = gr.Button("Translate")
    output_text = gr.Textbox(
        label="Translated Text",
        lines=8
    )
    audio_output = gr.Audio(
        label="Text To Speech"
    )
    translate_btn.click(
        fn=translate_text,
        inputs=[text_input, source, target],
        outputs=[output_text, audio_output]
    )
app.launch()