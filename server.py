#!/usr/bin/env python3
"""
Lokaler Server fuer das CNN-Labor.  Start:   python3 server.py   (dann im Browser http://localhost:8000)
Nur Python-Standardbibliothek noetig.
 - liefert die Dateien aus
 - /api/manifest listet automatisch alle Bilder in dataset/train/<klasse> und dataset/test/<klasse>
   (neu erzeugte Bilder werden also ohne weitere Schritte gefunden)
 - POST /api/model speichert das trainierte Modell als model.json
"""
import http.server, json, os, sys, threading, webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
EXT = ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif')
CLASSES = ['cat', 'dog', 'bird']

def manifest():
    m = {'classes': CLASSES, 'train': {}, 'test': {}}
    for sp in ('train', 'test'):
        for c in CLASSES:
            d = os.path.join('dataset', sp, c)
            m[sp][c] = sorted(f for f in os.listdir(d) if f.lower().endswith(EXT)) if os.path.isdir(d) else []
    return m

class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()
    def do_GET(self):
        if self.path.split('?')[0] == '/api/manifest':
            body = json.dumps(manifest()).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        else:
            super().do_GET()
    def do_POST(self):
        if self.path == '/api/model':
            n = int(self.headers.get('Content-Length', 0))
            data = self.rfile.read(n)
            try:
                json.loads(data)
                open('model.json', 'wb').write(data)
                self.send_response(204)
            except Exception:
                self.send_response(400)
            self.end_headers()
        else:
            self.send_response(404); self.end_headers()
    def log_message(self, *a): pass

if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler)
    url = f'http://localhost:{port}/'
    print('CNN-Labor laeuft:', url, '  (beenden mit Strg+C)')
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
