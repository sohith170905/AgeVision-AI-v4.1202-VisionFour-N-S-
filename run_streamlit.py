"""Initialize the inference runtime before starting Streamlit's session threads."""

if __name__ == "__main__":
    import sys

    from streamlit.web.cli import main

    # Resolve TensorFlow's lazy Keras API in the server process. Model weights
    # are still loaded on demand through the shared inference cache.
    from tensorflow.keras.models import load_model as _load_model  # noqa: F401

    main(
        args=["run", "app.py", "--server.fileWatcherType=none", *sys.argv[1:]],
        prog_name="streamlit",
    )
