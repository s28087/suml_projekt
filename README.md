# StressSense – predykcja poziomu stresu na podstawie rutyny dnia

StressSense to aplikacja webowa zbudowana z użyciem Streamlit, która przewiduje poziom stresu użytkownika
na podstawie podstawowych parametrów stylu życia. Aplikacja wykorzystuje wytrenowany model Machine Learning
(Random Forest Classifier).

## Funkcjonalność
- Wprowadzenie wartości:
  - liczba godzin snu
  - czas pracy dziennie
  - czas przed ekranem
  - poziom aktywności fizycznej (skala 0–3)
  - subiektywna ocena szczęścia (1–10)
  - poziom kontaktów społecznych (1–10)
- Predykcja poziomu stresu: **Low / Moderate / High**
- Wyświetlanie wpływu poszczególnych cech (feature importance)

## Wymagania
Python 3.10+
Wymagane biblioteki:
streamlit
pandas
numpy
scikit-learn

## Struktura projektu
Projekt podzielony jest na trzy główne części:
- warstwa danych i trenowania modelu (katalog src)
- zapisany model predykcyjny (katalog model)
- aplikacja webowa (katalog app)

## Uruchomienie lokalne
1. Utworzyć i aktywować środowisko wirtualne.
2. Zainstalować zależności z pliku requirements.txt.
3. (Opcjonalnie) wytrenować model, uruchamiając plik train_model.py w katalogu src.
4. Uruchomić aplikację poleceniem: streamlit run app/streamlit_app.py

## Uruchomienie u klienta
Użytkownik końcowy potrzebuje jedynie:
1.  Pythona
2. dostępu do przeglądarki internetowej
3. Nie jest wymagana ingerencja administratora systemu.

## Opis modelu
Finalnym modelem jest Random Forest Classifier.
Model przyjmuje wektor sześciu cech i zwraca etykietę stresu: Low, Moderate lub High.
Model został wybrany na podstawie porównania z Logistic Regression i uzyskał lepsze wyniki jakościowe.
