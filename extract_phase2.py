import pypdf
import re

reader = pypdf.PdfReader("/Users/art3m1s/Desktop/MPPI/references/2503.11717v1.pdf")
text = ""
for i in range(len(reader.pages)):
    text += reader.pages[i].extract_text() + " "
matches = re.finditer(r'.{0,250}phase shift.{0,250}', text, re.IGNORECASE | re.DOTALL)
for m in matches:
    print(m.group(0))
