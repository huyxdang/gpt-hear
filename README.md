# gpt-hear

An experiment to teach Qwen3-4B to accept audio input and respond based on what it hears. We use Modal for GPU compute.

| Directory | Purpose |
| --- | --- |
| [`data/`](data/) | Audio dataset preparation and preprocessing |
| [`train/`](train/) | Training code and Modal GPU jobs |
| [`eval/`](eval/) | Evaluation scripts and metrics |
| [`inference/`](inference/) | Model loading and response generation from audio |
| [`demo/`](demo/) | User interface for submitting audio and getting a response |
