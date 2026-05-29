import pypdf

reader = pypdf.PdfReader("/Users/art3m1s/Desktop/MPPI/references/2503.11717v1.pdf")
for i in range(len(reader.pages)):
    text = reader.pages[i].extract_text()
    if "SVGD" in text or "Stein" in text or "stein" in text:
        print(f"--- PAGE {i} ---")
        print(text)
