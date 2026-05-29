import sys
import os
try:
    import pypdf
except ImportError:
    os.system("pip install pypdf")
    import pypdf

folder = "/Users/art3m1s/Desktop/MPPI/references"
for file in os.listdir(folder):
    if file.endswith(".pdf"):
        path = os.path.join(folder, file)
        try:
            reader = pypdf.PdfReader(path)
            text = ""
            for i in range(min(3, len(reader.pages))):
                text += reader.pages[i].extract_text()
            if "SVGD" in text or "Stein" in text or "stein" in text:
                print(f"Found SVGD in {file}")
            if "Low-pass" in text or "filter" in text:
                print(f"Found filter in {file}")
        except Exception as e:
            print(f"Error {file}: {e}")
