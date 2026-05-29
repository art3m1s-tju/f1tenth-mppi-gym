import pypdf

reader = pypdf.PdfReader("/Users/art3m1s/Desktop/MPPI/references/2309.11040v3.pdf")
print("Title of 2309.11040v3:")
print(reader.pages[0].extract_text()[:500])

reader2 = pypdf.PdfReader("/Users/art3m1s/Desktop/MPPI/references/werner23a.pdf")
print("Title of werner23a:")
print(reader2.pages[0].extract_text()[:500])
