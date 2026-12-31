import type {
  Card,
  Combo,
  ComboKind,
  GamePhase,
  RoundResult,
  Seat,
  Standing,
} from '../game';

export type RoomVisibility = 'public' | 'private';
export type RoomStatus = 'waiting' | 'playing';

export interface User {
  readonly id: string;
  readonly username: string;
  readonly displayName: string;
  readonly createdAt: number;
  readonly lastLoginAt: number | null;
}

export interface SeatView {
  readonly seat: number;
  readonly name: string;
  readonly ai: boolean;
  readonly reserved: boolean;
  readonly ready: boolean;
  readonly connected: boolean;
  readonly isHost: boolean;
  readonly you: boolean;
  readonly empty: boolean;
}

export interface RoomView {
  readonly code: string;
  readonly name: string;
  readonly visibility: RoomVisibility;
  readonly target: number;
  readonly status: RoomStatus;
  readonly hostSeat: number | null;
  readonly hostName: string | null;
  readonly isHost: boolean;
  readonly yourSeat: number | null;
  readonly youActive: boolean;
  readonly youReserved: boolean;
  readonly canStart: boolean;
  readonly startHint: string;
  readonly createdAt: number;
  readonly startedAt: number | null;
  readonly seq: number;
  readonly seats: readonly SeatView[];
}

export interface RoomSummary {
  readonly code: string;
  readonly name: string;
  readonly visibility: RoomVisibility;
  readonly target: number;
  readonly status: RoomStatus;
  readonly hostName: string | null;
  readonly humans: number;
  readonly ai: number;
  readonly filled: number;
  readonly createdAt: number;
}

export type IdentityTone =
  | 'own'
  | 'enemy'
  | 'solo-revealed'
  | 'solo-hidden'
  | 'unknown';

export interface PlayerIdentity {
  readonly label: string;
  readonly tone: IdentityTone;
  readonly revealed: boolean;
}

export interface PlayerView {
  readonly seat: Seat;
  readonly name: string;
  readonly handCount: number;
  readonly showHand: readonly Card[] | null;
  readonly finished: boolean;
  readonly place: number | null;
  readonly score: number;
  readonly isAI: boolean;
  readonly connected: boolean;
  readonly isYou: boolean;
  readonly identity: PlayerIdentity;
}

export interface LastPlayView {
  readonly player: Seat;
  readonly cards: readonly Card[];
  readonly kind: ComboKind;
  readonly size: number;
  readonly combo: Combo;
}

export interface RoundView {
  readonly turn: Seat;
  readonly phase: 'playing' | 'over';
  readonly firstPlayMade: boolean;
  readonly revealedSolo: boolean;
  readonly revealedSoloSeat: Seat | null;
  readonly historyLength: number;
  readonly history: readonly {
    readonly player: Seat;
    readonly cards: readonly Card[];
    readonly combo: Combo;
  }[];
  readonly finishOrder: readonly Seat[];
  readonly trick: {
    readonly leader: Seat;
    readonly lastPlayer: Seat | null;
    readonly passes: number;
    readonly lastPlay: LastPlayView | null;
  };
  readonly result: RoundResult | null;
}

export interface InterView {
  readonly pendingReturn: Record<string, number>;
  readonly returnPool: readonly Card[];
  readonly pickSequence: readonly Seat[];
  readonly pickIndex: number;
  readonly yourNeed: number;
  readonly currentPicker: Seat | null;
}

export interface NextRoundView {
  readonly deadline: number;
  readonly confirmed: number;
  readonly youConfirmed: boolean;
  readonly canConfirm: boolean;
}

export type SetupPhase = 'deal' | 'confirm' | 'give' | 'distribute' | 'receive';

export interface SetupTributeView {
  readonly plan: unknown;
  readonly given: Readonly<Record<string, readonly Card[]>>;
  readonly received: Readonly<Record<string, readonly Card[]>>;
}

export interface SetupView {
  readonly phase: SetupPhase;
  readonly deadline: number | null;
  readonly confirmed: readonly Seat[];
  readonly youConfirmed: boolean;
  readonly startedAt: number;
  readonly handReadyAt: number;
  readonly giverOrder: readonly Seat[];
  readonly giverIndex: number;
  readonly giver: Seat | null;
  readonly givenSeats: readonly Seat[];
  readonly receiveConfirmed: readonly Seat[];
  readonly youReceiveConfirmed: boolean;
  readonly tribute: SetupTributeView | null;
}

export interface GameView {
  readonly roomCode: string;
  readonly roomStatus: RoomStatus;
  readonly phase: GamePhase;
  readonly target: number;
  readonly scores: readonly number[];
  readonly roundNumber: number;
  readonly viewerSeat: Seat;
  readonly actor: Seat | null;
  readonly hand: readonly Card[];
  readonly players: readonly PlayerView[];
  readonly round: RoundView;
  readonly inter: InterView | null;
  readonly deadline: number | null;
  readonly lastPass: { readonly seat: Seat; readonly at: number } | null;
  readonly lastPick: { readonly player: Seat; readonly cards: readonly Card[]; readonly at: number } | null;
  readonly returnInfo: { readonly returned: Readonly<Record<string, readonly Card[]>>; readonly picked: Readonly<Record<string, readonly Card[]>> } | null;
  readonly pickHoldUntil: number | null;
  readonly tribute: { readonly given: Readonly<Record<string, readonly Card[]>>; readonly received: Readonly<Record<string, readonly Card[]>> } | null;
  readonly nextRound: NextRoundView | null;
  readonly setup: SetupView | null;
  readonly canReveal: boolean;
  readonly standings: readonly Standing[] | null;
}

export interface LobbyState {
  readonly type: 'state';
  readonly lobby: { readonly rooms: readonly RoomSummary[] };
  readonly room: RoomView | null;
  readonly game: GameView | null;
}

export type ClientAction =
  | { readonly type: 'PLAY'; readonly cards: readonly string[] }
  | { readonly type: 'PASS' }
  | { readonly type: 'REVEAL' }
  | { readonly type: 'RETURN'; readonly cards: readonly string[] }
  | { readonly type: 'PICK'; readonly card: string }
  | { readonly type: 'CONFIRM_HAND' }
  | { readonly type: 'GIVE_CONFIRM' }
  | { readonly type: 'RECEIVE_CONFIRM' };


