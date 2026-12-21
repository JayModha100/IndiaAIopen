# Dellivery NDR Rescue

Automated, multilingual Cash-on-Delivery (COD) Non-Delivery Report (NDR) rescue service and Operations Console for Dellivery.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn
- **HTTP & Validation:** `httpx`, `pydantic`, `python-dotenv`, `tzdata`
- **Testing:** `pytest`

## Local Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables:

   ```bash
   cp .env.example .env
   ```

4. Run the development server:

   ```bash
   uvicorn app.main:app --reload
   ```

5. Run tests:

   ```bash
   pytest
   ```

## Documentation

- [M1 Discovery Note](docs/discovery.md)
- [Architecture Overview](ARCHITECTURE.md)
