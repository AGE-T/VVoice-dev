# Components made by others

The code of VibeVoice Studio itself is under the MIT License (`LICENSE`). The
following parts are the work of others and keep their own licences.

The LGPL, GPL and font licence texts are in `licenses`, those of the packages in
`runtime\packages` (`*.dist-info`, `onnxruntime`), that of Python is
`runtime\PYTHON_LICENSE.txt`.

## Models (`vibevoice-models`)

The networks were converted to ONNX for this application; Canary was also
rounded to half precision. Nothing else was changed in them.

| Model | By | Licence |
|---|---|---|
| [Canary 1B v2](https://huggingface.co/nvidia/canary-1b-v2), speech recognition | NVIDIA | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0), the steps of [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) | pyannote, Hervé Bredin and others, CNRS | MIT |
| [WeSpeaker ResNet34-LM, VoxCeleb](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM), voice prints | WeSpeaker, Wang et al. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Silero VAD](https://github.com/snakers4/silero-vad), finding speech | Copyright (c) 2020-present Silero Team | MIT |

## Libraries

| Library | Licence |
|---|---|
| [Qt 6 and PySide6](https://www.qt.io) | LGPL v3 |
| [FFmpeg](https://ffmpeg.org) (av\*.dll, sw\*.dll, built by Qt) | LGPL v2.1 or later |
| [ONNX Runtime](https://onnxruntime.ai) | MIT, Copyright (c) Microsoft Corporation |
| DirectML.dll | Microsoft Software License Terms, may be distributed with applications |
| Microsoft Visual C++ runtime | Microsoft Software License Terms, may be distributed with applications |
| [Python](https://www.python.org) | PSF License |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org) | BSD 3-Clause |
| [tokenizers](https://github.com/huggingface/tokenizers) | Apache License 2.0 |
| [libsndfile](https://libsndfile.github.io/libsndfile/), [soundfile](https://github.com/bastibe/python-soundfile) | LGPL v2.1 or later; BSD 3-Clause |
| [soxr](https://sourceforge.net/projects/soxr/), [python-soxr](https://github.com/dofuuz/python-soxr) | LGPL v2.1 or later |
| [PortAudio](https://www.portaudio.com), [sounddevice](https://python-sounddevice.readthedocs.io) | MIT |
| [cffi](https://cffi.readthedocs.io) | MIT |
| [python-docx](https://python-docx.readthedocs.io), [lxml](https://lxml.de) | MIT; BSD 3-Clause |
| [Lucide icons](https://lucide.dev) | ISC |
| [Inter](https://rsms.me/inter), [Libre Franklin](https://github.com/googlefonts/Libre-Franklin) fonts | SIL Open Font License 1.1 |

The LGPL libraries are separate DLL files and can be replaced with your own builds.

## MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
