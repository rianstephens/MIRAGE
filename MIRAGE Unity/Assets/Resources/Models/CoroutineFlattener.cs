using System;
using System.Collections;
using System.Collections.Generic;

/// <summary>
/// Steps nested coroutines (<c>yield return IEnumerator</c>) in the same rendered frame. Unity resumes a coroutine that yielded a nested
/// enumerator only in a later frame, even when the nested one finished without waiting, so each nesting level of the pipeline cost a
/// rendered frame per stage. Only real waits (<c>yield return null</c> or a yield instruction) reach Unity here.
/// </summary>
public static class CoroutineFlattener
{
    public static IEnumerator Flatten(IEnumerator routine)
    {
        var stack = new Stack<IEnumerator>();
        stack.Push(routine);
        while (stack.Count > 0)
        {
            var top = stack.Peek();
            bool advanced;
            try { advanced = top.MoveNext(); }
            catch
            {
                // Run the finally blocks of the enclosing routines (e.g. Pipeline.Complete) before the error ends the coroutine
                while (stack.Count > 0) (stack.Pop() as IDisposable)?.Dispose();
                throw;
            }
            if (!advanced) { stack.Pop(); continue; }
            if (top.Current is IEnumerator nested && !(nested is UnityEngine.CustomYieldInstruction)) stack.Push(nested);
            else yield return top.Current;
        }
    }
}
