import pypdf

reader = pypdf.PdfReader("/Users/art3m1s/Desktop/MPPI/references/2309.11040v3.pdf")
for i in range(len(reader.pages)):
    text = reader.pages[i].extract_text()
    if "SVGD" in text or "phi" in text or "stein" in text.lower():
        print(f"--- PAGE {i} ---")
        lines = text.split('\n')
        for line in lines:
            if 'k' in line or 'phi' in line or 'grad' in line or 'nabla' in line or 'SVGD' in line or 'J' in line:
                print(line)
