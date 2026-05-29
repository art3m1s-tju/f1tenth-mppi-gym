import pypdf

reader = pypdf.PdfReader("/Users/art3m1s/Desktop/MPPI/references/2503.11717v1.pdf")
for i in range(len(reader.pages)):
    text = reader.pages[i].extract_text()
    lines = text.split('\n')
    for line in lines:
        if "phase shift" in line.lower() or "chebyshev" in line.lower() or "zero-phase" in line.lower() or "filtfilt" in line.lower() or "lfilter" in line.lower():
            print(line)
