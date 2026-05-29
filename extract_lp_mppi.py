import pypdf

reader = pypdf.PdfReader("/Users/art3m1s/Desktop/MPPI/references/2503.11717v1.pdf")
for i in range(len(reader.pages)):
    text = reader.pages[i].extract_text()
    if "filter" in text.lower() or "butterworth" in text.lower():
        print(f"--- PAGE {i} ---")
        lines = text.split('\n')
        for line in lines:
            if 'filter' in line.lower() or 'butterworth' in line.lower() or 'filtfilt' in line.lower() or 'lfilter' in line.lower() or 'order' in line.lower() or 'cutoff' in line.lower():
                print(line)
