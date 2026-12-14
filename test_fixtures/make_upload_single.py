with open('test_fixtures/single_face_b64.txt', 'r') as f:
    b64 = f.read().strip()

js = f'''() => {{
    const b64 = "{b64}";
    const byteCharacters = atob(b64);
    const byteNumbers = new Array(byteCharacters.length);
    for (let i = 0; i < byteCharacters.length; i++) {{
        byteNumbers[i] = byteCharacters.charCodeAt(i);
    }}
    const byteArray = new Uint8Array(byteNumbers);
    const blob = new Blob([byteArray], {{type: "image/jpeg"}});
    const file = new File([blob], "single_face.jpg", {{type: "image/jpeg"}});

    const input = document.querySelector('input[type="file"]');
    if (!input) return "No file input found";

    const dataTransfer = new DataTransfer();
    dataTransfer.items.add(file);
    input.files = dataTransfer.files;

    input.dispatchEvent(new Event("change", {{ bubbles: true }}));
    input.dispatchEvent(new Event("input", {{ bubbles: true }}));
    return "Dispatched single_face.jpg upload";
}}'''

with open('test_fixtures/upload_single.js', 'w', encoding='utf-8') as out:
    out.write(js)
print("Wrote upload_single.js")
