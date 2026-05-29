import pypdf

reader = pypdf.PdfReader("/Users/art3m1s/Desktop/MPPI/references/2309.11040v3.pdf")
print("--- PAGE 3 ---")
print(reader.pages[2].extract_text())
print("--- PAGE 4 ---")
print(reader.pages[3].extract_text())
