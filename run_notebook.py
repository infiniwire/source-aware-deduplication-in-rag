"""Run the project notebook and save its outputs."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-only", action="store_true", help="Clear notebook outputs and exit.")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    path = root / "RAG_Deduplication_Experiment.ipynb"
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
    nbformat.validate(notebook)
    if args.build_only:
        nbformat.write(notebook, path)
        print(path, flush=True)
        return
    if args.smoke:
        boundary = next(
            index
            for index, cell in enumerate(notebook.cells)
            if cell.cell_type == "markdown" and "## 12." in cell.source
        )
        notebook.cells = notebook.cells[:boundary]
        path = root / "results" / "pilot_check.ipynb"
        path.parent.mkdir(exist_ok=True)
    print(path, flush=True)
    client = NotebookClient(
        notebook,
        timeout=None,
        kernel_name="cs6180-local",
        resources={"metadata": {"path": str(root)}},
    )

    def save_cell(cell, cell_index, execute_reply):
        nbformat.write(notebook, path)
        if cell.cell_type == "code":
            print(f"Saved cell {cell_index}", flush=True)
            for output in cell.get("outputs", []):
                if output.output_type == "stream":
                    print(output.text[-1500:], flush=True)

    client.on_cell_executed = save_cell
    try:
        client.execute()
    finally:
        nbformat.write(notebook, path)


if __name__ == "__main__":
    main()
