
from services.dataset_service import download_dataset
from ml_engine.dataset_loader import load_dataset
from ml_engine.training import train_models

dataset_id = "c390d05a-a2b3-4eed-9066-f9ae0a754e2e"

storage_uri = (
    "s3://automlops-datasets/datasets/"
    f"{dataset_id}/automlops_excel_upload_test.xlsx"
)

file_path = download_dataset(storage_uri)
df = load_dataset(file_path)

training_plan = {
    "target_column": "Subscribed?",
    "problem_type": "binary_classification",
    "numerical_features": [
        "Age in Years",
        "Annual Income ($)",
        "Units Sold",
        "Revenue (USD)",
        "Customer Rating (1-5)",
    ],
    "categorical_features": [
        "Region / Area",
        "Preferred Channel",
        "Product Category",
    ],
}

report, trained_models = train_models(df, training_plan)

print("\nTRAINING REPORT")
print(report)

print("\nTRAINED MODELS")
print(list(trained_models.keys()))
