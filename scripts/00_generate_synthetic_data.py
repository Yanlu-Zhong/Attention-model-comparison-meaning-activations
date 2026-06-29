from pathlib import Path
from attention_activation_modeling.synthetic_data import write_synthetic_data

if __name__ == "__main__":
    write_synthetic_data(Path("data/sample"))
    print("Wrote synthetic sample data to data/sample")
