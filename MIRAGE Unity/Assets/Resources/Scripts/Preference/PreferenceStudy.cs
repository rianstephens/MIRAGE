using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using TMPro;
using UnityEngine;
using UnityEngine.XR;

/// <summary>
/// Preferential Bayesian optimisation of the person DR with the participant in the loop (README, Preference BO).
///
/// Two copies of the Gaussian splat person stand side by side in front of the participant (<see cref="SplatPerson.SetPair"/>). Each
/// copy goes through the pipeline like a physical person and gets the bone DR of one option of the pair that the BO service
/// (PreferenceBO, BoTorch PairwiseGP + EUBO) proposes (<see cref="PreferenceSpace"/>: opacity and gradient fade for each of six body
/// regions, 12 parameters). The participant presses X on the left controller for the left person or A on the right controller for the right person
/// (Left/Right arrow keys on the PC). The service decides and logs which option is shown on which side.
///
/// Per trial: blank (both persons hidden, <see cref="BlankSeconds"/>) while the next pair is fetched, then both persons with their DR;
/// a choice counts only after <see cref="MinViewSeconds"/>. Each detected person is matched to the copy whose projected centre is
/// nearest to its bounding box centre (<see cref="PreferenceSpace.Side"/>); persons far from both copies get no DR. While the study runs,
/// the effect setup is bone opacity DR only (no class, body part or face DR, no blur or outlines).
/// </summary>
public class PreferenceStudy : MonoBehaviour, PoseRunner.IPersonBoneDr
{
    [Tooltip("Address of the BO service (PreferenceBO: uv run mirage-pbo serve). 127.0.0.1 when Unity runs on the PC (Editor, Link).")]
    public string ServiceUrl = "http://127.0.0.1:8765";
    [Tooltip("Participant code for the log file name: letters, digits, '_' or '-'. Not a name.")]
    public string Participant = "P00";
    [Tooltip("Seed of the initial design, the side order and the optimiser; -1 draws one from the clock (logged)")]
    public int Seed = -1;
    [Tooltip("Comparisons per session. 12 parameters need about 100 (rule of thumb of 10 evaluations per parameter, Loeppky et al. 2009)")]
    [Range(1, 500)] public int Trials = 100;
    [Tooltip("Initial pairs from the Sobol design before the model proposes pairs; 0 = max(4, parameters)")]
    [Range(0, 50)] public int InitialPairs;
    [Tooltip("Both persons hidden between trials (s)")]
    [Range(0f, 5f)] public float BlankSeconds = 0.75f;
    [Tooltip("Minimum viewing time before a choice counts (s); covers the pose tracker picking the persons up again")]
    [Range(0f, 10f)] public float MinViewSeconds = 2f;
    [Tooltip("Left/Right arrow keys choose as well (operator or a desktop test)")]
    public bool KeyboardChoices = true;

    public enum StudyPhase { Idle, Starting, Requesting, Blank, Viewing, Choosing, Sending, Done, Failed }

    public static PreferenceStudy Active { get; private set; }
    public StudyPhase Phase { get; private set; } = StudyPhase.Idle;
    public bool Running => Phase != StudyPhase.Idle && Phase != StudyPhase.Done && Phase != StudyPhase.Failed;
    public string Error { get; private set; }
    public int Trial => pair != null ? pair.trial : 0;
    /// <summary>Persons matched to the left and right option and other persons in the last field</summary>
    public int LeftPersons { get; private set; }
    public int RightPersons { get; private set; }
    public int OtherPersons { get; private set; }

    private PreferenceClient client;
    private PreferenceClient.Session session;
    private PreferenceClient.Pair pair;
    private Task<PreferenceClient.Session> sessionTask;
    private Task<PreferenceClient.Pair> pairTask;
    private Task<PreferenceClient.ChoiceReply> choiceTask;
    private int[] order;
    private int seed;
    private readonly float[] leftChannels = new float[Skeleton.BoneCount * Skeleton.Channels];
    private readonly float[] rightChannels = new float[Skeleton.BoneCount * Skeleton.Channels];
    private readonly float[] leftFades = new float[Skeleton.BoneCount];
    private readonly float[] rightFades = new float[Skeleton.BoneCount];
    private float phaseStart, onset;
    private bool previousLeft, previousRight;
    private long countedFrame = -1;
    private int leftCount, rightCount, otherCount;
    private Vector2 lastCopyU = new Vector2(float.NaN, float.NaN);

    private PipelineUIHandler handler;
    private bool applied; // the study replaced the effect setup, so stopping resets it
    private bool splatWasHidden; // the study showed the splat person, so stopping hides it again
    private PoseRunner poseRunner;
    private SplatPerson splat;
    private GameObject prompt;
    private TMP_Text promptText;

    /// <summary>The scene's study, created when there is none</summary>
    public static PreferenceStudy Ensure()
    {
        if (Active != null) return Active;
        var existing = FindAnyObjectByType<PreferenceStudy>();
        return existing != null ? existing : new GameObject("MIRAGE preference BO").AddComponent<PreferenceStudy>();
    }

    private void OnEnable() => Active = this;

    private void OnDisable()
    {
        if (Running) End();
        if (Active == this) Active = null;
        if (prompt != null) Destroy(prompt);
    }

    /// <summary>One line for the PC status (headset options)</summary>
    public string StatusLine
    {
        get
        {
            int total = session != null ? session.trials : Trials;
            string persons = $"persons L{LeftPersons} R{RightPersons} other {OtherPersons}";
            switch (Phase)
            {
                case StudyPhase.Idle: return "BO: idle (start the service: PreferenceBO, uv run mirage-pbo serve)";
                case StudyPhase.Starting: return "BO: connecting to " + ServiceUrl;
                case StudyPhase.Requesting: return $"BO: trial {Trial + 1}/{total}, waiting for the next pair";
                case StudyPhase.Blank: return $"BO: trial {Trial + 1}/{total}, blank";
                case StudyPhase.Viewing: return $"BO: trial {Trial + 1}/{total}, viewing, {persons}";
                case StudyPhase.Choosing: return $"BO: trial {Trial + 1}/{total}, choose (X left, A right), {persons}";
                case StudyPhase.Sending: return $"BO: trial {Trial + 1}/{total}, sending the choice";
                case StudyPhase.Done: return "BO: done, " + (session != null ? "log " + session.log : "");
                default: return "BO failed: " + Error;
            }
        }
    }

    /// <summary>Starts a session: bone DR only, the splat pair, and the first pair from the service</summary>
    public void Begin()
    {
        if (Running) return;
        Error = null;
        session = null;
        pair = null;
        handler = FindAnyObjectByType<PipelineUIHandler>();
        poseRunner = FindAnyObjectByType<PoseRunner>();
        splat = SplatPerson.Active;
        if (handler == null) { Fail("no settings panel (PipelineUIHandler) in this scene"); return; }
        if (poseRunner == null || !poseRunner.isActiveAndEnabled || !poseRunner.IsPrepared)
        {
            Fail("the pose model is not running (PoseEstimation object); bone DR needs it");
            return;
        }
        if (splat == null) { Fail("no splat person in this scene (it needs the Quest camera input)"); return; }

        // Per-person DR before the bone values below take effect: every person gets the value of its option or none
        poseRunner.PersonDr = this;
        // The bone values only switch the field effects on (opacity, blur) and inpainting; PersonDr replaces them for every person
        var carrier = new MiragePresetBones { fade = Skeleton.DefaultFade, items = new List<MiragePresetBone>() };
        foreach (string bone in Skeleton.BoneNames) carrier.items.Add(new MiragePresetBone { bone = bone, opacity = 1f });
        if (!handler.ApplyBoneDr("Preference BO", carrier, false))
        {
            poseRunner.PersonDr = null;
            Fail("the bone DR could not be applied: " + handler.LastPresetError);
            return;
        }
        applied = true;
        splatWasHidden = !splat.Visible;
        if (splatWasHidden) splat.SetVisible(true, false);
        splat.SetPair(true);
        splat.Suppressed = true;
        PlacePrompt();

        seed = Seed >= 0 ? Seed : Environment.TickCount & 0x7fffffff;
        client = new PreferenceClient(ServiceUrl);
        sessionTask = client.CreateSession(new PreferenceClient.SessionRequest
        {
            participant = Participant, seed = seed, trials = Trials, initial = InitialPairs
        });
        SetPhase(StudyPhase.Starting);
    }

    /// <summary>Stops the session (the service keeps its log), removes the pair and the DR</summary>
    public void End()
    {
        bool wasRunning = Running;
        SetPhase(StudyPhase.Idle);
        sessionTask = null;
        pairTask = null;
        choiceTask = null;
        Restore();
        if (wasRunning) Debug.Log("[MIRAGE PBO] Session stopped.", this);
    }

    private void Restore()
    {
        if (poseRunner != null && ReferenceEquals(poseRunner.PersonDr, this)) poseRunner.PersonDr = null;
        if (splat != null)
        {
            splat.Suppressed = false;
            if (splat.PairMode) splat.SetPair(false);
            if (splatWasHidden) splat.SetVisible(false, false);
        }
        splatWasHidden = false;
        if (handler != null && applied) handler.ResetDr();
        applied = false;
    }

    private void Update()
    {
        bool left = XRControllerInput.PrimaryButton(XRNode.LeftHand), right = XRControllerInput.PrimaryButton(XRNode.RightHand);
        bool leftPressed = left && !previousLeft, rightPressed = right && !previousRight;
        previousLeft = left;
        previousRight = right;
        string input = leftPressed || rightPressed ? "controller" : null;
        if (KeyboardChoices && input == null)
        {
            leftPressed = Input.GetKeyDown(KeyCode.LeftArrow);
            rightPressed = Input.GetKeyDown(KeyCode.RightArrow);
            if (leftPressed || rightPressed) input = "keyboard";
        }

        try
        {
            Step(leftPressed, rightPressed, input);
        }
        catch (Exception exception)
        {
            Fail(exception.Message);
        }
        UpdatePrompt();
    }

    private void Step(bool leftPressed, bool rightPressed, string input)
    {
        float now = Time.realtimeSinceStartup;
        switch (Phase)
        {
            case StudyPhase.Starting:
                if (!Completed(sessionTask, out session)) return;
                if (!PreferenceSpace.TryOrder(session.names, out order, out string error)) throw new InvalidOperationException(error);
                Debug.Log($"[MIRAGE PBO] Session {session.session}: participant {Participant}, seed {seed}, {session.trials} trials " +
                          $"({session.initial} initial), log PreferenceBO/logs/{session.log}", this);
                RequestPair();
                break;
            case StudyPhase.Requesting:
                if (!Completed(pairTask, out var next)) return;
                if (next.done)
                {
                    Finish(next.best);
                    return;
                }
                pair = next;
                PreferenceSpace.ToBones(pair.left, order, leftChannels, leftFades);
                PreferenceSpace.ToBones(pair.right, order, rightChannels, rightFades);
                Debug.Log($"[MIRAGE PBO] Trial {pair.trial + 1} ({pair.phase})\n  left:  {PreferenceSpace.Describe(session.names, pair.left)}\n" +
                          $"  right: {PreferenceSpace.Describe(session.names, pair.right)}", this);
                SetPhase(StudyPhase.Blank, keepStart: true);
                break;
            case StudyPhase.Blank:
                if (now - phaseStart < BlankSeconds || !splat.Visible || !splat.Placed || !splat.Loaded) return;
                splat.Suppressed = false;
                onset = now;
                SetPhase(StudyPhase.Viewing);
                break;
            case StudyPhase.Viewing:
                if (now - onset >= MinViewSeconds) SetPhase(StudyPhase.Choosing);
                break;
            case StudyPhase.Choosing:
                if (!leftPressed && !rightPressed) return;
                string choice = leftPressed ? "left" : "right";
                float responseMs = (now - onset) * 1000f;
                if (LeftPersons == 0 || RightPersons == 0)
                    Debug.LogWarning($"[MIRAGE PBO] Trial {pair.trial + 1}: the last field had {LeftPersons} left and {RightPersons} right persons; " +
                                     "a copy without a detected person showed no DR (logged with the choice).", this);
                Debug.Log($"[MIRAGE PBO] Trial {pair.trial + 1}: {choice} ({input}, {responseMs:0} ms)", this);
                choiceTask = client.Send(session.session, new PreferenceClient.Choice
                {
                    trial = pair.trial, choice = choice, response_ms = responseMs,
                    client = new PreferenceClient.ClientInfo
                    {
                        stereo = FindAnyObjectByType<QuestPassthroughCameraInput>()?.StereoActive ?? false, min_view_s = MinViewSeconds,
                        left_persons = LeftPersons, right_persons = RightPersons, other_persons = OtherPersons,
                        copy_u_left = Mathf.Min(lastCopyU.x, lastCopyU.y), copy_u_right = Mathf.Max(lastCopyU.x, lastCopyU.y), input = input
                    }
                });
                splat.Suppressed = true; // the blank starts with the choice
                SetPhase(StudyPhase.Sending);
                break;
            case StudyPhase.Sending:
                if (!Completed(choiceTask, out var reply)) return;
                if (reply.done) Finish(reply.best);
                else RequestPair();
                break;
        }
    }

    private void RequestPair()
    {
        splat.Suppressed = true;
        pairTask = client.Next(session.session);
        SetPhase(StudyPhase.Requesting, keepStart: Phase == StudyPhase.Sending);
    }

    private void Finish(PreferenceClient.Best best)
    {
        splat.Suppressed = true;
        if (best != null && best.model != null && best.model.Length == session.names.Length)
            Debug.Log($"[MIRAGE PBO] Done after {best.comparisons} comparisons. Posterior-mean optimum: " +
                      $"{PreferenceSpace.Describe(session.names, best.model)} (utility {best.model_mean:0.00} ± {best.model_std:0.00}). " +
                      $"Log: PreferenceBO/logs/{session.log}", this);
        SetPhase(StudyPhase.Done);
        Restore();
    }

    private void Fail(string message)
    {
        Error = message;
        Debug.LogError("[MIRAGE PBO] " + message, this);
        SetPhase(StudyPhase.Failed);
        Restore();
    }

    /// <summary>Phases measure their time from their start; the blank keeps the start of the request so the wait counts toward it</summary>
    private void SetPhase(StudyPhase phase, bool keepStart = false)
    {
        if (!keepStart) phaseStart = Time.realtimeSinceStartup;
        Phase = phase;
    }

    private static bool Completed<T>(Task<T> task, out T result)
    {
        result = default;
        if (task == null || !task.IsCompleted) return false;
        if (task.IsFaulted) throw task.Exception?.GetBaseException() ?? new InvalidOperationException("request failed");
        if (task.IsCanceled) throw new InvalidOperationException("request cancelled");
        result = task.Result;
        if (result == null) throw new InvalidOperationException("empty reply from the service");
        return true;
    }

    /// <summary>Per-person DR for <see cref="PoseRunner"/>: the option of the copy the person is matched to, else none</summary>
    public bool TryGetPersonDr(PoseTrack track, Vector2 fieldContentSize, long frameId, float[] boneChannels, float[] boneFades)
    {
        if (frameId != countedFrame)
        {
            if (countedFrame >= 0)
            {
                LeftPersons = leftCount;
                RightPersons = rightCount;
                OtherPersons = otherCount;
            }
            countedFrame = frameId;
            leftCount = rightCount = otherCount = 0;
        }
        bool showing = Phase == StudyPhase.Viewing || Phase == StudyPhase.Choosing;
        int side = -1;
        if (showing && splat != null && fieldContentSize.x > 0f && splat.TryGetCopyPositions(frameId, out var copies))
        {
            lastCopyU = copies;
            side = PreferenceSpace.Side(0.5f * (track.X1 + track.X2) / fieldContentSize.x, copies.x, copies.y);
        }
        if (side == 0)
        {
            Array.Copy(leftChannels, boneChannels, leftChannels.Length);
            Array.Copy(leftFades, boneFades, leftFades.Length);
            leftCount++;
        }
        else if (side == 1)
        {
            Array.Copy(rightChannels, boneChannels, rightChannels.Length);
            Array.Copy(rightFades, boneFades, rightFades.Length);
            rightCount++;
        }
        else
        {
            PreferenceSpace.NoDr(boneChannels, boneFades);
            otherCount++;
        }
        return true;
    }

    private const float PromptScale = 0.0008f;           // canvas units to metres at 1 m from the viewer
    private const float PromptHeightUnits = 220f;
    private const float PromptMarginMeters = 0.15f;      // gap between the persons' heads and the prompt's bottom edge

    /// <summary>World-space prompt (the headset draws it over the video); <see cref="FollowPair"/> keeps it above the pair</summary>
    private void PlacePrompt()
    {
        var head = Camera.main;
        if (head == null) return;
        if (prompt == null)
        {
            prompt = new GameObject("MIRAGE preference prompt");
            var canvas = prompt.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.sortingOrder = 100;
            var rect = (RectTransform)prompt.transform;
            rect.sizeDelta = new Vector2(900f, PromptHeightUnits);
            prompt.transform.localScale = Vector3.one * PromptScale;
            var background = new GameObject("Background", typeof(RectTransform), typeof(UnityEngine.UI.Image));
            background.transform.SetParent(prompt.transform, false);
            var backgroundRect = (RectTransform)background.transform;
            backgroundRect.anchorMin = Vector2.zero;
            backgroundRect.anchorMax = Vector2.one;
            backgroundRect.sizeDelta = Vector2.zero;
            background.GetComponent<UnityEngine.UI.Image>().color = new Color(0f, 0f, 0f, 0.55f);
            var text = new GameObject("Text", typeof(RectTransform), typeof(TextMeshProUGUI)).GetComponent<TextMeshProUGUI>();
            text.transform.SetParent(prompt.transform, false);
            text.rectTransform.anchorMin = Vector2.zero;
            text.rectTransform.anchorMax = Vector2.one;
            text.rectTransform.sizeDelta = new Vector2(-30f, -20f);
            text.fontSize = 46f;
            text.alignment = TextAlignmentOptions.Center;
            text.raycastTarget = false;
            promptText = text;
        }
        var space = head.transform.parent;
        if (space != null) prompt.transform.SetParent(space, true);
        var forward = Vector3.ProjectOnPlane(head.transform.forward, Vector3.up);
        if (forward.sqrMagnitude < 1e-4f) forward = Vector3.forward;
        forward.Normalize();
        // Until the pair is placed: 1 m ahead, 0.25 m above the eyes
        prompt.transform.SetPositionAndRotation(head.transform.position + forward * 1f + Vector3.up * 0.25f, Quaternion.LookRotation(forward));
        prompt.transform.localScale = Vector3.one * PromptScale;
    }

    /// <summary>
    /// Puts the prompt above the pair's heads, centred between the copies and facing the viewer, scaled with the viewer distance. It follows
    /// the pair when it is moved (floor placement), so it never covers a body region being rated.
    /// </summary>
    private void FollowPair()
    {
        var head = Camera.main;
        var root = splat != null ? splat.PlacementRoot : null;
        if (head == null || root == null || !splat.Placed || !splat.Loaded) return;
        var toPair = Vector3.ProjectOnPlane(root.position - head.transform.position, Vector3.up);
        float distance = toPair.magnitude;
        if (distance < 1e-3f) return;
        float centre = SplatPlacement.LabelAbove(splat.HeightMeters, distance, PromptHeightUnits * PromptScale, PromptMarginMeters, out float scale);
        prompt.transform.SetPositionAndRotation(root.position + Vector3.up * centre, Quaternion.LookRotation(toPair / distance));
        prompt.transform.localScale = Vector3.one * (PromptScale * scale);
    }

    private void UpdatePrompt()
    {
        if (prompt == null) return;
        bool visible = Phase != StudyPhase.Idle;
        if (prompt.activeSelf != visible) prompt.SetActive(visible);
        if (!visible || promptText == null) return;
        FollowPair();
        int total = session != null ? session.trials : Trials;
        string text;
        switch (Phase)
        {
            case StudyPhase.Starting: text = "Connecting..."; break;
            case StudyPhase.Viewing: text = $"Pair {Trial + 1} of {total}\nLook at both persons"; break;
            case StudyPhase.Choosing: text = $"Pair {Trial + 1} of {total}: which do you prefer?\nLeft person: X        Right person: A"; break;
            case StudyPhase.Done: text = "Done. Thank you."; break;
            case StudyPhase.Failed: text = "Stopped: " + Error; break;
            default: text = "Next pair..."; break;
        }
        if (promptText.text != text) promptText.text = text;
    }
}
