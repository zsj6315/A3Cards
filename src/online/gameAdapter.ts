import type {
  Card,
  GameState,
  InterRoundState,
  RoundState,
  Seat,
  TributePlan,
} from '../game';
import type { GameView, RoomView } from './types';
import type { Position } from '../table/view';

const EMPTY_PLAN: TributePlan = {
  givers: [],
  receivers: [],
  x: 0,
  baseX: 0,
  revealedX: 0,
  revealed: false,
  poolSize: 0,
};

export function playerNames(room: RoomView): string[] {
  return [0, 1, 2, 3].map((seat) => (
    room.seats.find((current) => current.seat === seat)?.name ?? `座位 ${seat + 1}`
  ));
}

export function positionsFor(viewerSeat: Seat): Record<Seat, Position> {
  const result = {} as Record<Seat, Position>;
  for (const seat of [0, 1, 2, 3] as const) {
    const relative = (seat - viewerSeat + 4) % 4;
    result[seat] = relative === 0
      ? 'bottom'
      : relative === 1
      ? 'right'
      : relative === 2
      ? 'top'
      : 'left';
  }
  return result;
}

export function toGameState(view: GameView): GameState {
  const players = [0, 1, 2, 3].map((seat) => {
    const player = view.players.find((current) => current.seat === seat);
    let hand: Card[] = [];
    if (player?.isYou) hand = [...view.hand];
    else if (player?.showHand) hand = [...player.showHand];
    return {
      id: seat as Seat,
      hand,
      finished: player?.finished ?? false,
      place: player?.place ?? undefined,
    };
  });

  const last = view.round.trick.lastPlay;
  const revealedSoloSeat = view.round.revealedSolo
    ? view.round.revealedSoloSeat
    : null;
  const round: RoundState = {
    roundNumber: view.roundNumber,
    players,
    teams: revealedSoloSeat === null
      ? { solo: false, groups: [] }
      : { solo: true, soloSeat: revealedSoloSeat, groups: [] },
    turn: view.round.turn,
    trick: {
      leader: view.round.trick.leader,
      lastPlay: last
        ? { player: last.player, cards: [...last.cards], combo: last.combo }
        : null,
      lastPlayer: view.round.trick.lastPlayer,
      passes: view.round.trick.passes,
    },
    finishOrder: [...view.round.finishOrder],
    phase: view.round.phase,
    revealedSolo: view.round.revealedSolo,
    firstPlayMade: view.round.firstPlayMade,
    history: view.round.history.map((play) => ({
      player: play.player,
      cards: [...play.cards],
      combo: play.combo,
    })),
    result: view.round.result,
  };

  const inter: InterRoundState | null = view.inter
    ? {
        plan: EMPTY_PLAN,
        pendingReturn: { ...view.inter.pendingReturn },
        returnPool: [...view.inter.returnPool],
        pickSequence: [...view.inter.pickSequence],
        pickIndex: view.inter.pickIndex,
      }
    : null;

  return {
    phase: view.phase,
    target: view.target,
    scores: [...view.scores],
    roundNumber: view.roundNumber,
    seed: 0,
    round,
    previousResult: view.phase === 'roundOver' || view.phase === 'matchOver'
      ? view.round.result
      : null,
    inter,
    history: [],
    standings: view.standings ? [...view.standings] : null,
    lastTribute: null,
  };
}
