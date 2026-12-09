"""
STEP 0 - Your first Gradio web page (about 10 lines of real code).

CONCEPT / ANALOGY
  Gradio is a *shop-window builder*. You write a normal Python function
  (the kitchen); Gradio builds the window (a web page) in front of it, so a
  person can type something in, press a button, and see the result.

RUN
  uv run python step0_hello_gradio.py
  then open  http://127.0.0.1:7860   (press Ctrl+C in the terminal to stop)
"""
import gradio as gr


# 1) A plain Python function. It knows NOTHING about web pages.
def greet(name: str) -> str:
    return "Hello " + name + "!"


# 2) gr.Interface wraps the function in a web page. It needs three things:
#      fn      -> the function to wrap
#      inputs  -> which widget collects the input   ("text", "audio", "image" ...)
#      outputs -> which widget shows the result
demo = gr.Interface(fn=greet, inputs="text", outputs="text")

# 3) Start a small web server on YOUR computer only (127.0.0.1 = "this machine").
#    The `if __name__` guard means: only start the server when we run this file
#    directly, not when another file imports it (the tests do that).
if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
