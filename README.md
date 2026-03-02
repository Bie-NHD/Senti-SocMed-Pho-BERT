# Python API documentation for bie-nhd/visobert-multi-task

API Endpoints: 1

1. Install the Python client [docs](https://www.gradio.app/guides/getting-started-with-the-python-client) if you don't already have it installed.

```bash
pip install gradio_client
```

2. Find the API endpoint below corresponding to your desired function in the app. Copy the code snippet, replacing the placeholder values with your own input data. If this is a private Space, you may need to pass your Hugging Face token as well. [Read more](https://www.gradio.app/guides/getting-started-with-the-python-client#connecting-to-a-hugging-face-space).

### API Name: /predict

```python
from gradio_client import Client

client = Client("bie-nhd/visobert-multi-task")
result = client.predict(
	text="Hello!!",
	task="all",
	api_name="/predict"
)
print(result)
```

Accepts 2 parameters:

text:

- Type: str
- Required
- The input value that is provided in the text Textbox component.

task:

- Type: Literal['all', 'sentiment', 'topic', 'hate_speech']
- Default: "all"
- The input value that is provided in the task Dropdown component.

Returns 1 element:

- Type: str
- The output value that appears in the "Result" Textbox component.
