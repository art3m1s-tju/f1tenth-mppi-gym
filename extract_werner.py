import pypdf

reader = pypdf.PdfReader("/Users/art3m1s/Desktop/MPPI/references/werner23a.pdf")
text = ""
for i in range(len(reader.pages)):
    text += reader.pages[i].extract_text() + "\n"
import re
matches = re.finditer(r'.{0,200}filter.{0,200}', text, re.IGNORECASE | re.DOTALL)
for m in matches:
    print(m.group(0))
