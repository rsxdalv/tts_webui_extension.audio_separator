import os
import time

import gradio as gr

from tts_webui.utils.get_path_from_root import get_path_from_root
from tts_webui.utils.list_dir_models import unload_model_button
from tts_webui.utils.manage_model_state import manage_model_state
from tts_webui.utils.open_folder import open_folder

MODEL_DIR = get_path_from_root("data", "models", "audio_separator")
OUTPUT_DIR = get_path_from_root("outputs", "audio_separator")

# A short list to start from. Any other file name from `audio-separator --list_models`
# can be typed into the box.
MODELS = [
    ("UVR-MDX-NET Inst HQ 3 (instrumental / vocals)", "UVR-MDX-NET-Inst_HQ_3.onnx"),
    ("Kim Vocal 2 (vocals)", "Kim_Vocal_2.onnx"),
    ("UVR-MDX-NET Karaoke 2 (lead / backing vocals)", "UVR_MDXNET_KARA_2.onnx"),
    ("VR 2_HP-UVR (instrumental / vocals)", "2_HP-UVR.pth"),
    ("VR DeEcho-DeReverb", "UVR-DeEcho-DeReverb.pth"),
    ("VR DeNoise", "UVR-DeNoise.pth"),
    ("BS-Roformer 1297 (instrumental / vocals)", "model_bs_roformer_ep_317_sdr_12.9755.ckpt"),
]


@manage_model_state("audio_separator")
def get_separator(model_name):
    from audio_separator.separator import Separator

    separator = Separator(model_file_dir=MODEL_DIR, output_dir=OUTPUT_DIR)
    # downloads the model on first use
    separator.load_model(model_filename=model_name)
    return separator


def separate(input_audio, model_name):
    if not input_audio:
        raise gr.Error("Add an input audio file first.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    outputs = get_separator(model_name).separate(input_audio)

    # The output names carry only the input's name, so each run gets its own folder.
    run_dir = os.path.join(OUTPUT_DIR, f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{time.time_ns() % 1_000_000:06d}")
    os.makedirs(run_dir)
    stems = []
    for output in outputs:
        name = os.path.basename(output)
        target = os.path.join(run_dir, name)
        os.replace(os.path.join(OUTPUT_DIR, name), target)
        stems.append(target)

    if not stems:
        raise gr.Error("The model produced no output, see the console for details.")

    first, second = (stems + [None, None])[:2]
    return first, second, stems


def open_output_folder():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    open_folder(OUTPUT_DIR)


def ui():
    gr.Markdown(
        """
    # Audio Separator
    Splits audio into stems (for example vocals and instrumental) with the UVR models, using
    [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator).
    A model is downloaded the first time it is used.
    """
    )
    with gr.Row(equal_height=False):
        with gr.Column():
            input_audio = gr.Audio(label="Input Audio", type="filepath")
            model_name = gr.Dropdown(
                label="Model",
                choices=MODELS,  # type: ignore
                value=MODELS[0][1],
                allow_custom_value=True,
            )
            button = gr.Button("Separate", variant="primary")
            unload_model_button("audio_separator")
        with gr.Column():
            stem_1 = gr.Audio(label="Stem 1", type="filepath", interactive=False)
            stem_2 = gr.Audio(label="Stem 2", type="filepath", interactive=False)
            files = gr.File(label="All stems", file_count="multiple", interactive=False)
            gr.Button("Open outputs folder").click(fn=open_output_folder)

    button.click(
        fn=separate,
        inputs=[input_audio, model_name],
        outputs=[stem_1, stem_2, files],
        api_name="audio_separator",
    )


def extension__tts_generation_webui():
    ui()
    return {
        "package_name": "tts_webui_extension.audio_separator",
        "name": "Audio Separator",
        "requirements": "git+https://github.com/rsxdalv/tts_webui_extension.audio_separator@main",
        "description": "Audio Separator allows separating audio files into multiple audio files.",
        "extension_type": "interface",
        "extension_class": "audio-conversion",
        "author": "rsxdalv",
        "extension_author": "rsxdalv",
        "license": "MIT",
        "website": "https://github.com/nomadkaraoke/python-audio-separator",
        "extension_website": "https://github.com/rsxdalv/tts_webui_extension.audio_separator",
        "extension_platform_version": "0.0.1",
    }


if __name__ == "__main__":
    if "demo" in locals():
        locals()["demo"].close()
    with gr.Blocks() as demo:
        ui()

    demo.launch()
