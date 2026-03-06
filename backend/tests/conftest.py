"""Shared test fixtures and configuration."""

import csv
import os
import tempfile
from pathlib import Path

import pytest

# Set test environment before importing app modules
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="datagenie_test_")
os.environ["DEBUG"] = "true"
os.environ["REDIS_URL"] = "redis://localhost:6379/1"  # Use DB 1 for tests


@pytest.fixture
def data_dir() -> Path:
    """Return the test data directory."""
    return Path(os.environ["DATA_DIR"])


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """Create a sample CSV file for testing."""
    file_path = tmp_path / "sales_data.csv"
    rows = [
        ["order_id", "product", "region", "revenue", "quantity", "date"],
        ["ORD-001", "Widget A", "North", "150.00", "3", "2024-01-15"],
        ["ORD-002", "Widget B", "South", "89.99", "1", "2024-01-16"],
        ["ORD-003", "Widget A", "East", "300.00", "6", "2024-01-17"],
        ["ORD-004", "Gadget X", "West", "45.50", "2", "2024-01-18"],
        ["ORD-005", "Widget B", "North", "179.98", "2", "2024-01-19"],
        ["ORD-006", "Gadget X", "South", "91.00", "4", "2024-01-20"],
        ["ORD-007", "Widget A", "East", "750.00", "15", "2024-02-01"],
        ["ORD-008", "Widget C", "West", "25.00", "1", "2024-02-02"],
        ["ORD-009", "Widget A", "North", "600.00", "12", "2024-02-03"],
        ["ORD-010", "Gadget X", "South", "136.50", "6", "2024-02-04"],
        ["ORD-011", "Widget B", "East", "269.97", "3", "2024-02-05"],
        ["ORD-012", "Widget C", "West", "50.00", "2", "2024-02-06"],
        ["ORD-013", "Widget A", "North", "450.00", "9", "2024-02-07"],
        ["ORD-014", "Gadget X", "South", "227.50", "10", "2024-02-08"],
        ["ORD-015", "Widget B", "East", "89.99", "1", "2024-02-09"],
        ["ORD-016", "Widget A", "West", "200.00", "4", "2024-02-10"],
        ["ORD-017", "Widget C", "North", "75.00", "3", "2024-02-11"],
        ["ORD-018", "Gadget X", "South", "45.50", "2", "2024-02-12"],
        ["ORD-019", "Widget B", "East", "539.94", "6", "2024-02-13"],
        ["ORD-020", "Widget A", "West", "100.00", "2", "2024-02-14"],
    ]

    with open(file_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    return file_path


@pytest.fixture
def malformed_csv(tmp_path: Path) -> Path:
    """Create a CSV with issues: mixed delimiters, encoding quirks, empty rows."""
    file_path = tmp_path / "malformed.csv"
    content = (
        "# Report generated 2024-03-01\n"
        "# Source: Sales DB\n"
        "name,value,category\n"
        "Alice,100,A\n"
        "Bob,200,B\n"
        ",150,A\n"
        "Charlie,,C\n"
        "Diana,300,A\n"
    )
    file_path.write_text(content, encoding="utf-8")
    return file_path


@pytest.fixture
def large_csv(tmp_path: Path) -> Path:
    """Create a larger CSV for performance testing (10K rows)."""
    import random

    file_path = tmp_path / "large_data.csv"
    products = ["Widget A", "Widget B", "Gadget X", "Gadget Y", "Tool Z"]
    regions = ["North", "South", "East", "West", "Central"]

    with open(file_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "product", "region", "revenue", "quantity"])
        for i in range(10000):
            writer.writerow([
                i + 1,
                random.choice(products),
                random.choice(regions),
                round(random.uniform(10, 1000), 2),
                random.randint(1, 50),
            ])

    return file_path
