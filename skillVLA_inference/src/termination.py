"""Add consecutive termination checks to the existing single-robot runtime."""
import math


def consecutive_runtime(base):
    class ConsecutiveRuntime(base):
        def __init__(self,*args,termination_consecutive_steps=1,**kwargs):
            if type(termination_consecutive_steps) is not int or termination_consecutive_steps<1:
                raise ValueError('termination_consecutive_steps는 1 이상의 정수여야 합니다.')
            self.termination_consecutive_steps=termination_consecutive_steps
            self.termination_streak=0
            super().__init__(*args,**kwargs)

        def reset(self):
            self.termination_streak=0
            return super().reset()

        def _start_skill(self,batch_index,codes):
            # Reset on every occurrence, including a repeated skill code.
            self.termination_streak=0
            return super()._start_skill(batch_index,codes)

        def _terminator_fired(self,progress,probability):
            fired=super()._terminator_fired(progress,probability)
            if self.termination_consecutive_steps==1:
                return fired  # Preserve the original runtime decision exactly.
            if len(self._executed_skill_steps)!=1:
                raise ValueError('연속 termination 확인은 단일 로봇 평가용입니다.')
            eligible=self._executed_skill_steps[0]>=self.min_skill_steps
            if eligible and fired and math.isfinite(probability):
                self.termination_streak+=1
            else:
                self.termination_streak=0
            return self.termination_streak>=self.termination_consecutive_steps

    return ConsecutiveRuntime
