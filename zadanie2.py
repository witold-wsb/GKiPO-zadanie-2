import cv2
import numpy as np
import matplotlib.pyplot as plt
import urllib.request
from urllib.error import HTTPError, URLError

def load_remote_image(url):
    try:
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        req = urllib.request.urlopen(url)
        arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Nie udało się zdekodować obrazka.")
        return img
    except (HTTPError, URLError) as e:
        print(f"Błąd pobierania obrazka: {e}")
        return None
    except Exception as e:
        print(f"Nieoczekiwany błąd: {e}")
        return None


def display_histograms(img):
    if img is None:
        print("Brak obrazu do analizy.")
        return
    
    plt.figure(figsize=(15, 10))

    # Wykres 1. Histogram jasności (grayscale)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plt.subplot(2, 2, 1)
    plt.hist(gray.ravel(), 256, [0, 256], color='gray', alpha=0.8)
    plt.title('Histogram jasności (grayscale)')
    plt.xlabel('Wartość piksela')
    plt.ylabel('Liczba pikseli')

    # Wykresy 2-4. Histogramy dla kanałów RGB
    colors = ('r', 'g', 'b')
    channels = ('Czerwony', 'Zielony', 'Niebieski')
    for i, (col, channel) in enumerate(zip(colors, channels), 2):
        hist = cv2.calcHist([img], [i-2], None, [256], [0, 256])
        plt.subplot(2, 2, i)
        plt.plot(hist, color=col, label=channel)
        plt.title(f'Histogram kanału {channel}')
        plt.xlabel('Wartość piksela (0-255)')
        plt.ylabel('Liczba pikseli')
        plt.legend()

    plt.tight_layout()
    plt.show()


def evaluate_image_quality(img):
    if img is None:
        return 0, "brak obrazka"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()

    # Podstawowe statystyki
    total_pixels = gray.size
    mean_brightness = np.mean(gray)
    std_dev = np.std(gray)
    min_val = np.min(gray)
    max_val = np.max(gray)
    dynamic_range = max_val - min_val

    # Clipping (prześwietlenie / niedoświetlenie)
    clipped_shadows = np.sum(hist[:10]) / total_pixels * 100   # % pikseli w cieniach (0-9)
    clipped_highlights = np.sum(hist[-10:]) / total_pixels * 100  # % pikseli w światłach (246-255)

    # Ocena kontrastu (im bliżej pełnego zakresu 0-255 i wyższe odchylenie standardowe, tym lepiej)
    contrast_score = min(100, (dynamic_range / 255) * 80 + (std_dev / 127.5) * 20)

    # Kara za clipping
    clipping_penalty = 0
    if clipped_shadows > 5:
        clipping_penalty += (clipped_shadows - 5) * 2
    if clipped_highlights > 5:
        clipping_penalty += (clipped_highlights - 5) * 2

    # Kara za zbyt wąski zakres dynamiczny (słaby kontrast)
    if dynamic_range < 100:
        contrast_penalty = (100 - dynamic_range) * 0.6
    else:
        contrast_penalty = 0

    # Ocena końcowa
    quality_score = max(0, min(100, contrast_score - clipping_penalty - contrast_penalty))

    # Interpretacja
    if quality_score >= 85:
        description = "Bardzo dobra jakość - szeroki zakres dynamiczny, dobry kontrast, minimalny clipping."
    elif quality_score >= 70:
        description = "Dobra jakość - akceptowalny kontrast i rozkład jasności."
    elif quality_score >= 50:
        description = "Średnia jakość - zauważalny brak kontrastu lub lekki clipping."
    elif quality_score >= 30:
        description = "Słaba jakość - niski kontrast lub silne prześwietlenie/niedoświetlenie."
    else:
        description = "Bardzo słaba jakość - obraz prawie bez detali (silny clipping lub bardzo niski kontrast)."

    print(f"\n=== OCENA JAKOŚCI ZDJĘCIA ===")
    print(f"Średnia jasność: {mean_brightness:.1f}/255")
    print(f"Odchylenie standardowe (kontrast): {std_dev:.1f}")
    print(f"Zakres dynamiczny: {min_val}-{max_val} ({dynamic_range}/255)")
    print(f"Clipping cieni: {clipped_shadows:.1f}%")
    print(f"Clipping świateł: {clipped_highlights:.1f}%")
    print(f"Wynik jakości: {quality_score:.1f}/100")
    print(f"Opis: {description}")

    return quality_score, description

if __name__ == "__main__":
    # 1. Wczytaj zdalne zdjęcie
    url = "https://upload.wikimedia.org/wikipedia/commons/thumb/1/15/Red_Apple.jpg/330px-Red_Apple.jpg"	
    print("Pobieranie zdjęcia...")
    picture = load_remote_image(url)

    if picture is not None:
        print(f"Zdjęcie wczytane pomyślnie! Rozmiar: {picture.shape}")

        # 2. Wyświetl histogram dla całego zdjęcia oraz dla każdego z trzech kanałów.
        display_histograms(picture)

        # 3. Ocena jakości na podstawie histogramu
        evaluate_image_quality(picture)
    else:
        print("Nie udało się wczytać zdjęcia.")
        
    input()
