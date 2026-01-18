#funziona
# Questo script classifica i tweet in italiano come NO-VAX o NON NO-VAX.
import csv  # Per leggere/scrivere file CSV
import requests  # Per inviare richieste HTTP al server Ollama
import json  # Per gestire i dati JSON
from concurrent.futures import ThreadPoolExecutor  # Per parallelizzare le richieste

# URL del server Ollama
OLLAMA_URL = "http://localhost:11435/api/generate"

# Funzione per classificare i tweet con Ollama
def classifica_tweet_con_gemma(testo):
    # Prompt aggiornato per la classificazione
    prompt = f"Sei un assistente linguistico incaricato di analizzare la posizione implicita in brevi testi. Dato un tweet, devi determinare se il contenuto esprime una posizione critica o oppositiva rispetto al tema trattato (in tal caso rispondi 'YES') oppure non esprime opposizione o è neutro/positivo (in tal caso rispondi 'NO'). Regola Rispondi solo con 'YES' o 'NO'. Esempio: Tweet: 'Ci stanno ingannando tutti!' Risposta: 'YES'. Esempio: Tweet: 'Finalmente una buona notizia!' Risposta: 'NO'. Tweet: '{testo}' Risposta:"

    payload = {
        "model": "llama3.1:8b",
        "prompt": prompt,
    }
    
    try:
        # Invio della richiesta HTTP POST al server Ollama
        response = requests.post(OLLAMA_URL, json=payload, stream=True)
        response.raise_for_status()
        
        # Concatenazione della risposta in un unico testo
        full_response = ""
        for line in response.iter_lines():
            if line:  # Ignora righe vuote
                chunk = line.decode('utf-8')
                try:
                    # Parse del JSON
                    data = json.loads(chunk)  # Usa il modulo JSON integrato
                    if "response" in data:
                        response_text = data["response"]
                        full_response += response_text.strip()
                    # Interrompi se la risposta è marcata come completata
                    if data.get("done", False):
                        break
                except Exception as e:
                    print(f"Errore durante l'elaborazione del chunk: {e}")
        
        # Controlla la lunghezza della risposta e restituisci "YES" se supera 5 caratteri
        if len(full_response.strip()) > 5:
            return "YES"
        return full_response.strip()
    except Exception as e:
        print(f"Errore durante la classificazione: {e}")
        return "Errore"

# Funzione per classificare un batch di righe in parallelo
#Ho preferito lavorare in parallelo per una quesstione di tempistiche, nel caso di avere un file CSV con 27000 righe, il tempo di attesa sarebbe stato lungo
# e quindi ho deciso di usare il multithreading per velocizzare il processo, comunque il tempo per elaborare 27000 righe è di circa 1 ora e 10 minuti
def classifica_batch(righe):
    risultati = []
    with ThreadPoolExecutor(max_workers=40) as executor:  # Usa 40 thread per parallelizzare
        future_to_riga = {executor.submit(classifica_tweet_con_gemma, riga["clean_text"]): riga for riga in righe}
        for future in future_to_riga:
            riga = future_to_riga[future]
            try:
                classificazione = future.result()  # Ottieni il risultato della classificazione
                riga["classificazione"] = classificazione  # Aggiungi la classificazione alla riga
                risultati.append(riga)  # Salva la riga aggiornata
            except Exception as e:
                print(f"Errore durante la classificazione della riga: {e}")
    return risultati

# Leggi il file CSV e classifica i testi in parallelo(per rendere l'elaborazione più veloce)
def leggi_e_classifica_file_csv(nome_file):
    risultati = []
    batch_size = 100  # Numero di righe da elaborare in parallelo per batch
    with open(nome_file, mode='r', encoding='utf-8') as file:
        reader = csv.DictReader(file)  # Usa DictReader per leggere le colonne per nome
        batch = []
        for riga in reader:
            batch.append(riga)
            if len(batch) == batch_size:  # Quando il batch è pieno, elaboralo
                risultati.extend(classifica_batch(batch))
                batch = []  # Svuota il batch
        if batch:  # Elabora le righe rimanenti
            risultati.extend(classifica_batch(batch))
    return risultati

# Salva i risultati in un nuovo file CSV
def salva_risultati_csv(nome_file_output, risultati):
    with open(nome_file_output, mode='w', encoding='utf-8', newline='') as file:
        fieldnames = list(risultati[0].keys())  # Usa le intestazioni originali + "classificazione"
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()  # Scrivi le intestazioni
        writer.writerows(risultati)  # Scrivi le righe aggiornate

# Nome del file CSV in input e output
#Ho preferito creare un nuovo file in output ogni volta rispetto al andare a modificare ik file in input, se andavo a sovrascrivere il file iniziale, nel caso di errori durante 
# l'elaborazione avrei dovuto riscaricare il file originale
file_input = 'posts_cleaned_it_only.csv'  # Il file CSV con i tweet
file_output = 'posts_cleaned_it_only_LLAMA_finale.csv'  # Il file CSV con i risultati

# Classifica i testi e salva i risultati
risultati = leggi_e_classifica_file_csv(file_input)
salva_risultati_csv(file_output, risultati)
print(f"Classificazione completata. Risultati salvati in '{file_output}'.")

























