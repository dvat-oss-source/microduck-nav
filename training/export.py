"""Load the custom tasks before running upstream normalized ONNX export."""

from .tasks import register

if __name__ == "__main__":
    register()
    from mjlab_microduck.export import main

    main()
