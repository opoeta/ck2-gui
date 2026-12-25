"""The engine kept open between tests of a frame, so that only the first one waits for the model.
Run by the engine's own Python in the engine's folder (procs.KeptEngine):
    keep_engine.py ENGINE      then one JSON list of infer.py's arguments per line on stdin
"@@done" ends each test. The model waits in the computer's memory: between tests the GPU is free, for other programs too.
An error ends the process: what a failed run leaves on the GPU goes with it."""
import json
import sys


def main(engine):
    sys.path.insert(0, engine)
    import infer
    import sitecustomize  # the start-up hook: jobs.engine_hook
    import torch
    load, model = infer.load_model, None

    def once(*a, **kw):
        nonlocal model
        if model is None:
            model = load(*a, **kw)
        return model
    infer.load_model = once
    for line in sys.stdin:
        turn = sitecustomize.wait_turn()
        sys.argv = ["infer.py", *json.loads(line)]
        infer.main()
        model.cpu()
        torch.cuda.empty_cache()
        if turn:
            turn.close()
        print("@@done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
