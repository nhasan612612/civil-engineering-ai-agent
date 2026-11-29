# AI Civil Engineering Design Agent (MVP)

## What this prototype does
- Accepts a natural-language project description.
- Extracts basic dimensions, floor count, bedrooms, bathrooms and parking count using simple pattern matching.
- Generates a schematic space layout.
- Displays an interactive Plotly drawing.
- Runs basic geometry checks.
- Exports a CAD-compatible DXF and a JSON project report.

## Important limitations
This is an early demonstration, not a professional engineering design system. The current layout algorithm divides a rectangle into schematic cells. It does not design real walls, openings, stairs, structural members, foundations, roads, drainage networks, or utilities. It does not establish code compliance or structural safety. Do not use its outputs for permitting or construction. Obtain review and approval from appropriately licensed professionals.

## Run locally
1. Install Python 3.10 or newer.
2. Extract this project folder.
3. Open a terminal in the folder.
4. Create and activate a virtual environment (recommended):
   - Windows: `py -m venv .venv` then `.venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
5. Install dependencies:
   `pip install -r requirements.txt`
6. Start the app:
   `streamlit run app.py`
7. Open the local URL printed in the terminal (usually http://localhost:8501).

## Next development steps
1. Replace the regex parser with an LLM that returns validated structured JSON.
2. Add separate geometry modules for building, structural, road, drainage and site workflows.
3. Add jurisdiction selection and versioned code-rule libraries.
4. Add real room adjacency, wall thickness, door/window and accessibility logic.
5. Add unit tests and DXF round-trip checks.
6. Add user accounts, project storage, audit logs and professional approval workflows.
