using System;
using System.Net.Http;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;

/// <summary>
/// Client of the preference BO service (PreferenceBO/mirage_pbo/server.py), JSON over HTTP. Uses System.Net.Http, so the player setting
/// "Allow downloads over HTTP" (UnityWebRequest only) can stay off. Awaited on the main thread, the calls continue on the main thread.
/// </summary>
public sealed class PreferenceClient
{
    private static readonly HttpClient Http = new HttpClient { Timeout = TimeSpan.FromSeconds(180) };
    private readonly string baseUrl;

    public PreferenceClient(string baseUrl) => this.baseUrl = (baseUrl ?? "").TrimEnd('/');

    [Serializable]
    public class SessionRequest
    {
        public string participant;
        public int seed;
        public int trials;
        public int initial;
        public string space = "opacity12";
    }

    [Serializable]
    public class Session
    {
        public string session;
        public string[] names;
        public float[] low;
        public float[] high;
        public int trials;
        public int initial;
        public string log;
    }

    [Serializable]
    public class Best
    {
        public float[] model;
        public float model_mean;
        public float model_std;
        public float[] shown;
        public float shown_mean;
        public int comparisons;
    }

    [Serializable]
    public class Pair
    {
        public bool done;
        public int trial;
        public string phase;
        public float[] left;
        public float[] right;
        public Best best;
    }

    [Serializable]
    public class ClientInfo
    {
        public bool stereo;
        public float min_view_s;
        public int left_persons;
        public int right_persons;
        public int other_persons;
        public float copy_u_left;
        public float copy_u_right;
        public string input;
    }

    [Serializable]
    public class Choice
    {
        public int trial;
        public string choice;
        public float response_ms;
        public ClientInfo client;
    }

    [Serializable]
    public class ChoiceReply
    {
        public int comparisons;
        public bool done;
        public Best best;
    }

    [Serializable]
    private class ErrorReply
    {
        public string error;
    }

    public Task<Session> CreateSession(SessionRequest request) => Post<Session>("/sessions", JsonUtility.ToJson(request));
    public Task<Pair> Next(string session) => Post<Pair>($"/sessions/{session}/next", "{}");
    public Task<ChoiceReply> Send(string session, Choice choice) => Post<ChoiceReply>($"/sessions/{session}/choice", JsonUtility.ToJson(choice));

    private async Task<T> Post<T>(string path, string json)
    {
        HttpResponseMessage response;
        try
        {
            using var content = new StringContent(json, Encoding.UTF8, "application/json");
            response = await Http.PostAsync(baseUrl + path, content);
        }
        catch (Exception exception) when (exception is HttpRequestException || exception is TaskCanceledException)
        {
            throw new InvalidOperationException($"The preference BO service at {baseUrl} does not answer ({exception.Message}). " +
                                                "Start it: cd PreferenceBO; uv run mirage-pbo serve", exception);
        }
        using (response)
        {
            string body = await response.Content.ReadAsStringAsync();
            if (!response.IsSuccessStatusCode)
            {
                string message = body;
                try { message = JsonUtility.FromJson<ErrorReply>(body)?.error ?? body; }
                catch (ArgumentException) { }
                throw new InvalidOperationException($"Preference BO service {path}: {(int)response.StatusCode} {message}");
            }
            return JsonUtility.FromJson<T>(body);
        }
    }
}
